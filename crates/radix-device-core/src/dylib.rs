//! Minimal cross-platform dynamic library loader (`dlopen`/`dlsym`/`dlclose` on Unix,
//! `LoadLibraryW`/`GetProcAddress`/`FreeLibrary` on Windows) for runtime driver discovery
//! (`libcuda`, `libamdhip64`) without compile-time SDK or third-party loader dependencies.

#[cfg(unix)]
use std::ffi::CString;
use std::ffi::{CStr, c_void};
use std::mem::{align_of, size_of};
#[cfg(unix)]
use std::sync::Mutex;

/// Serializes `dlopen`/`dlsym`/`dlerror` calls on Unix where `dlerror` uses process-global state.
#[cfg(unix)]
static DLERROR_LOCK: Mutex<()> = Mutex::new(());

/// An open handle to a dynamically loaded shared library.
pub struct DynamicLibrary {
    handle: *mut c_void,
}

// SAFETY: OS dynamic-library handles (`dlopen` / `HMODULE`) are process-global handles that can
// be shared and closed from any thread; symbol resolution on Unix serializes `dlerror` via
// `DLERROR_LOCK`.
unsafe impl Send for DynamicLibrary {}
// SAFETY: see `Send` impl above.
unsafe impl Sync for DynamicLibrary {}

impl DynamicLibrary {
    /// Open a dynamic library by name or path.
    ///
    /// # Errors
    ///
    /// Returns an error string when `name` contains an interior NUL byte or the OS loader
    /// cannot open the library.
    ///
    /// # Safety
    ///
    /// Loading a native shared library executes its platform initializers (`constructor` /
    /// `DllMain`). Callers must load only trusted system driver libraries.
    pub unsafe fn open(name: &str) -> Result<Self, String> {
        #[cfg(unix)]
        {
            let c_name = CString::new(name)
                .map_err(|_| format!("library name contains interior NUL byte: {name:?}"))?;
            let _guard = DLERROR_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: clear any stale `dlerror` message, then call `dlopen` with a NUL-terminated path.
            unsafe {
                let _prev = libc::dlerror();
                let handle = libc::dlopen(c_name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
                if handle.is_null() {
                    return Err(last_dlerror());
                }
                Ok(Self { handle })
            }
        }
        #[cfg(windows)]
        {
            use std::ffi::OsStr;
            use std::os::windows::ffi::OsStrExt;
            use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;

            if name.contains('\0') {
                return Err(format!("library name contains interior NUL byte: {name:?}"));
            }
            let wide: Vec<u16> = OsStr::new(name)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 string.
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            if handle.is_null() {
                return Err(std::io::Error::last_os_error().to_string());
            }
            Ok(Self { handle })
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _unused = name;
            Err("dynamic library loading is not supported on this target".to_owned())
        }
    }

    /// Resolve an exported symbol from this library as a function or data pointer of type `T`.
    ///
    /// `name_with_nul` must end with a single trailing NUL byte (`'\0'`).
    ///
    /// # Errors
    ///
    /// Returns an error string when `T` is not pointer-sized, `name_with_nul` is not a valid
    /// NUL-terminated C string, or the symbol is not exported.
    ///
    /// # Safety
    ///
    /// `T` must be the exact ABI function-pointer (or data-pointer) type of the named symbol,
    /// and the returned pointer must not be used after `self` is dropped.
    pub unsafe fn symbol<T: Copy>(&self, name_with_nul: &str) -> Result<T, String> {
        if size_of::<T>() != size_of::<*mut c_void>() || align_of::<T>() > align_of::<*mut c_void>()
        {
            return Err(format!(
                "symbol type {} is not pointer-sized",
                std::any::type_name::<T>()
            ));
        }
        let c_name = CStr::from_bytes_with_nul(name_with_nul.as_bytes())
            .map_err(|_| format!("symbol name is not NUL-terminated: {name_with_nul:?}"))?;
        let raw = self.raw_symbol(c_name)?;
        // SAFETY: `T` is `Copy`, has the exact size of `*mut c_void`, alignment <= `*mut c_void`,
        // and the caller guarantees `T` matches the resolved symbol's ABI type.
        Ok(unsafe { std::ptr::read((&raw const raw).cast::<T>()) })
    }

    fn raw_symbol(&self, c_name: &CStr) -> Result<*mut c_void, String> {
        #[cfg(unix)]
        {
            let _guard = DLERROR_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: `self.handle` is a live `dlopen` handle and `c_name` is NUL-terminated.
            unsafe {
                let _prev = libc::dlerror();
                let ptr = libc::dlsym(self.handle, c_name.as_ptr());
                let err = libc::dlerror();
                if !err.is_null() {
                    return Err(CStr::from_ptr(err).to_string_lossy().into_owned());
                }
                if ptr.is_null() {
                    return Err(format!(
                        "symbol {} resolved to null",
                        c_name.to_string_lossy()
                    ));
                }
                Ok(ptr)
            }
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::GetProcAddress;

            // SAFETY: `self.handle` is a live `HMODULE` and `c_name` is NUL-terminated ASCII.
            let proc = unsafe { GetProcAddress(self.handle, c_name.as_ptr().cast()) };
            match proc {
                Some(func) => Ok(func as *mut c_void),
                None => Err(std::io::Error::last_os_error().to_string()),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _unused = c_name;
            Err("dynamic library loading is not supported on this target".to_owned())
        }
    }
}

impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        #[cfg(unix)]
        // SAFETY: `self.handle` was returned by `dlopen` and is closed exactly once on drop.
        unsafe {
            let _rc = libc::dlclose(self.handle);
        }
        #[cfg(windows)]
        // SAFETY: `self.handle` was returned by `LoadLibraryW` and is freed exactly once on drop.
        unsafe {
            let _rc = windows_sys::Win32::Foundation::FreeLibrary(self.handle);
        }
    }
}

#[cfg(unix)]
unsafe fn last_dlerror() -> String {
    // SAFETY: called while holding `DLERROR_LOCK` immediately after a failed `dlopen`.
    let err = unsafe { libc::dlerror() };
    if err.is_null() {
        "unknown dynamic loader error".to_owned()
    } else {
        // SAFETY: `dlerror` returns a valid NUL-terminated C string until the next dl* call.
        unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned()
    }
}

#[cfg(test)]
#[path = "dylib_test.rs"]
mod tests;
