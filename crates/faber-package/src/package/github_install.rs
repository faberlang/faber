//! GitHub package source parsing and bounded downloads.

#[cfg(test)]
#[path = "github_install_test.rs"]
mod tests;

use std::path::{Path, PathBuf};

/// Scoped `@owner/package[@ver]` release package specifier.
pub use super::release_registry::ScopedSpec;
/// HTTP response supplied to an injected GitHub request transport.
pub use faber_leaf_net::http::Fetched as HttpResponse;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GithubSpec {
    pub owner: String,
    pub repo: String,
    pub member: Option<String>,
    pub reference: Option<String>,
}

impl GithubSpec {
    pub fn parse(input: &str) -> Result<Self, String> {
        let input = input.strip_prefix("github:").unwrap_or(input);
        let (path, reference) = match input.split_once('@') {
            Some((path, r)) if !r.is_empty() && !r.contains('@') => (path, Some(r.to_owned())),
            Some(_) => return Err("invalid GitHub reference".into()),
            None => (input, None),
        };
        let parts: Vec<_> = path.split('/').collect();
        let valid = |s: &str| {
            !s.is_empty()
                && s != "."
                && s != ".."
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        };
        if !(2..=3).contains(&parts.len()) || !parts.iter().all(|s| valid(s)) {
            return Err("expected GitHub owner/repo[/member][@ref]".into());
        }
        if reference
            .as_deref()
            .is_some_and(|r| r.len() > 255 || !r.split('/').all(valid))
        {
            return Err("invalid GitHub reference".into());
        }
        Ok(Self {
            owner: parts[0].into(),
            repo: parts[1].into(),
            member: parts.get(2).map(|s| (*s).into()),
            reference,
        })
    }
}

const LIMIT: usize = 128 * 1024 * 1024;

/// Pick a token without ever putting it in an error or a provenance record.
pub fn select_token(
    gh: Option<String>,
    github: Option<String>,
    fallback: impl FnOnce() -> Option<String>,
) -> Option<String> {
    [gh, github]
        .into_iter()
        .flatten()
        .find(|s| !s.is_empty())
        .or_else(fallback)
        .filter(|s| !s.is_empty() && s.bytes().all(|b| (0x21..=0x7e).contains(&b)))
}

fn token() -> Option<String> {
    select_token(
        std::env::var("GH_TOKEN").ok(),
        std::env::var("GITHUB_TOKEN").ok(),
        || {
            let output = std::process::Command::new("gh")
                .args(["auth", "token"])
                .stderr(std::process::Stdio::null())
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }
            Some(String::from_utf8(output.stdout).ok()?.trim().to_owned())
        },
    )
}

fn get(url: &str, credential: Option<&str>) -> Result<Vec<u8>, String> {
    request_using(url, credential, |url, headers| {
        faber_leaf_net::http::fetch_https(url, headers, LIMIT).map_err(|_| ())
    })
}

/// Construct an authenticated GitHub API request and sanitize all failure diagnostics.
///
/// # Errors
/// Returns a generic transport error or an actionable HTTP status without response content.
pub fn request_using(
    url: &str,
    credential: Option<&str>,
    transport: impl FnOnce(&str, &[(String, String)]) -> Result<HttpResponse, ()>,
) -> Result<Vec<u8>, String> {
    if !url.starts_with("https://api.github.com/") {
        return Err("invalid GitHub API URL".into());
    }
    if credential
        .is_some_and(|token| token.is_empty() || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)))
    {
        return Err("invalid GitHub credential".into());
    }
    let mut headers = vec![
        ("User-Agent".into(), "faber-library".into()),
        ("Accept".into(), "application/vnd.github+json".into()),
    ];
    if let Some(credential) = credential {
        headers.push(("Authorization".into(), format!("Bearer {credential}")));
    }
    // Transport errors and response bodies are deliberately omitted: either can contain secrets.
    let response = transport(url, &headers).map_err(|_| "GitHub request failed".to_string())?;
    if response.body.len() > LIMIT {
        return Err("GitHub response exceeds size limit".into());
    }
    if !(200..300).contains(&response.status) {
        return Err(format!(
            "GitHub request failed (HTTP {}); check repository access and set GH_TOKEN or GITHUB_TOKEN or run gh auth login",
            response.status
        ));
    }
    Ok(response.body)
}

/// Issue an authenticated GitHub API request using the ambient credential.
///
/// # Errors
/// Returns a sanitized transport or HTTP failure.
pub fn request(url: &str) -> Result<Vec<u8>, String> {
    let credential = token();
    get(url, credential.as_deref())
}

/// Name of a prebuilt release asset for this executable role and platform.
pub fn asset_name(executable: &str) -> String {
    format!("{executable}{}", std::env::consts::EXE_SUFFIX)
}

/// Issue a release-asset download using the ambient credential, asking for octet-stream content.
///
/// # Errors
/// Returns a sanitized transport or HTTP failure.
pub fn request_asset(url: &str) -> Result<Vec<u8>, String> {
    let credential = token();
    request_asset_using(url, credential.as_deref(), |url, headers| {
        faber_leaf_net::http::fetch_https(url, headers, LIMIT).map_err(|_| ())
    })
}

/// Download a commit-pinned source archive into a temporary directory.
///
/// # Errors
/// Returns an error for invalid metadata, network failures, or unsafe archives.
pub fn download(spec: &GithubSpec) -> Result<(tempfile::TempDir, PathBuf, String), String> {
    let credential = token();
    download_using(spec, |url| get(url, credential.as_deref()))
}

/// Resolve and unpack a GitHub package using a caller-supplied request transport.
///
/// # Errors
/// Returns an error for invalid metadata, requests, or unsafe archives.
pub fn download_using(
    spec: &GithubSpec,
    mut request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(tempfile::TempDir, PathBuf, String), String> {
    // Specs may also be constructed by library callers; validate before forming any URL.
    let spelling = format!(
        "{}/{}{}{}",
        spec.owner,
        spec.repo,
        spec.member
            .as_ref()
            .map(|m| format!("/{m}"))
            .unwrap_or_default(),
        spec.reference
            .as_ref()
            .map(|r| format!("@{r}"))
            .unwrap_or_default()
    );
    if GithubSpec::parse(&spelling)? != *spec {
        return Err("invalid GitHub spec".into());
    }
    let api = format!("https://api.github.com/repos/{}/{}", spec.owner, spec.repo);
    let requested = spec
        .reference
        .as_deref()
        .unwrap_or("HEAD")
        .replace('/', "%2F");
    let metadata = request(&format!("{api}/commits/{requested}"))?;
    if metadata.len() > LIMIT {
        return Err("GitHub response exceeds size limit".into());
    }
    let value: serde_json::Value =
        serde_json::from_slice(&metadata).map_err(|_| "invalid GitHub commit metadata")?;
    let sha = value
        .get("sha")
        .and_then(|v| v.as_str())
        .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or("invalid GitHub commit SHA")?
        .to_ascii_lowercase();
    let archive = request(&format!("{api}/tarball/{sha}"))?;
    if archive.len() > LIMIT {
        return Err("GitHub response exceeds size limit".into());
    }
    let temp = tempfile::tempdir().map_err(|e| e.to_string())?;
    unpack(&archive, temp.path(), &sha)?;
    let root = temp.path().join("source");
    let selected = match &spec.member {
        Some(member) => super::local_install::workspace_member(&root, member)?,
        None => root,
    };
    Ok((temp, selected, sha))
}

fn unpack(bytes: &[u8], dest: &std::path::Path, sha: &str) -> Result<(), String> {
    use std::io::Read;
    use std::path::Component;
    let source = dest.join("source");
    std::fs::create_dir(&source).map_err(|e| e.to_string())?;
    // Consume the entire gzip stream so its CRC and trailer are verified before accepting
    // any files. Bound headers and padding as well as the extracted payload.
    const MAX_TAR: u64 = LIMIT as u64 + 32 * 1024 * 1024;
    let decoder = flate2::read::GzDecoder::new(bytes);
    let mut decoded = Vec::new();
    decoder
        .take(MAX_TAR + 1)
        .read_to_end(&mut decoded)
        .map_err(|_| "invalid gzip archive")?;
    if decoded.len() as u64 > MAX_TAR {
        return Err("archive expands beyond size limit".into());
    }
    let mut tar = tar::Archive::new(std::io::Cursor::new(decoded));
    let mut root = None;
    let mut count = 0usize;
    let mut total = 0u64;
    for entry in tar.entries().map_err(|_| "invalid GitHub archive")? {
        let mut entry = entry.map_err(|_| "invalid GitHub archive")?;
        count += 1;
        if count > 20_000 {
            return Err("archive has too many entries".into());
        }
        // Git archives can start with a global PAX commit comment. It is
        // metadata, not the repository directory. Accept only Git's exact
        // record for the commit resolved above, before any filesystem entry.
        if count == 1 && entry.header().entry_type().is_pax_global_extensions() {
            let expected = format!("52 comment={sha}\n");
            if entry.path_bytes().as_ref() != b"pax_global_header"
                || entry.size() != expected.len() as u64
            {
                return Err("invalid Git archive metadata".into());
            }
            let mut comment = [0; 52];
            entry
                .read_exact(&mut comment)
                .map_err(|_| "truncated Git archive metadata")?;
            if comment != expected.as_bytes() {
                return Err("Git archive commit mismatch".into());
            }
            continue;
        }
        let path = entry
            .path()
            .map_err(|_| "invalid archive path")?
            .into_owned();
        let mut components = path.components();
        let top = match components.next() {
            Some(Component::Normal(name)) => name.to_owned(),
            _ => return Err("invalid archive root".into()),
        };
        if root.as_ref().is_some_and(|r| r != &top) {
            return Err("archive has multiple roots".into());
        }
        root = Some(top);
        let mut relative = PathBuf::new();
        for component in components {
            match component {
                Component::Normal(name) => relative.push(name),
                _ => return Err("unsafe archive path".into()),
            }
        }
        if relative.components().count() > 64 {
            return Err("archive nesting exceeds limit".into());
        }
        let kind = entry.header().entry_type();
        if relative.as_os_str().is_empty() {
            if !kind.is_dir() {
                return Err("invalid archive root".into());
            }
            continue;
        }
        let target = source.join(relative);
        if kind.is_dir() {
            std::fs::create_dir_all(target).map_err(|e| e.to_string())?;
        } else if kind.is_file() {
            let size = entry.size();
            total = total.checked_add(size).ok_or("archive size overflow")?;
            if total > LIMIT as u64 {
                return Err("archive exceeds size limit".into());
            }
            std::fs::create_dir_all(target.parent().ok_or("invalid archive path")?)
                .map_err(|e| e.to_string())?;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(target)
                .map_err(|e| e.to_string())?;
            let written = std::io::copy(&mut entry.by_ref().take(size + 1), &mut file)
                .map_err(|_| "invalid archive file")?;
            if written != size {
                return Err("truncated archive file".into());
            }
        } else {
            return Err("archive contains a link or special file".into());
        }
    }
    if root.is_none() {
        return Err("empty GitHub archive".into());
    }
    Ok(())
}

/// Build one declared plugin entry of a screened snapshot with this `faber` executable's clif
/// build and return the binary. The entry is routed through the package compiler so its imports
/// resolve against the snapshot.
///
/// # Errors
/// Returns an error when the build fails or does not produce exactly one executable.
pub fn compile(snapshot: &Path, entry: &str) -> Result<Vec<u8>, String> {
    use std::process::Stdio;
    let out = snapshot
        .parent()
        .ok_or("invalid snapshot location")?
        .join(format!(
            "build-{}",
            entry.trim_end_matches(".fab").replace('/', "_")
        ));
    let status = crate::cli_reentry_command()
        .map_err(|e| e.to_string())?
        .args(["build", "--target", "clif", "--package", "--out-dir"])
        .arg(&out)
        .arg(snapshot.join(entry))
        .stdin(Stdio::null())
        .status()
        .map_err(|_| "cannot run the faber build for this package".to_string())?;
    if !status.success() {
        return Err(format!("plugin build failed ({status})"));
    }
    let mut produced = Vec::new();
    for entry in std::fs::read_dir(&out)
        .map_err(|e| e.to_string())?
        .flatten()
    {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_file()
            && path.extension().is_none_or(|e| e != "d")
            && path
                .to_str()
                .is_some_and(|p| !p.ends_with(".o") && !p.ends_with(".rlib"))
        {
            produced.push(path);
        }
    }
    match produced.as_slice() {
        [binary] => std::fs::read(binary).map_err(|e| e.to_string()),
        _ => Err("plugin build produced no single executable".into()),
    }
}

/// SHA-256 hex digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = handroll::Sha256::new();
    hash.update(bytes);
    hash.finalize_hex()
}

/// Check a fetched binary against its companion `.sha256` text (`<hex>` or `<hex>  <name>`).
///
/// # Errors
/// Returns an error when the companion is malformed or the digest differs.
pub fn verify_checksum(binary: &[u8], companion: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(companion)
        .map_err(|_| "checksum companion is not UTF-8".to_string())?;
    let expected = text.split_whitespace().next().unwrap_or_default();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("checksum companion is malformed".into());
    }
    let actual = sha256_hex(binary);
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(format!(
            "checksum mismatch: release asset is {actual}, companion says {expected}"
        ));
    }
    Ok(())
}

/// Request a release asset through the API with an authenticated octet-stream download.
///
/// # Errors
/// Returns a sanitized transport or HTTP failure; response bodies never carry credentials.
pub fn request_asset_using(
    url: &str,
    credential: Option<&str>,
    transport: impl FnOnce(&str, &[(String, String)]) -> Result<HttpResponse, ()>,
) -> Result<Vec<u8>, String> {
    if !url.starts_with("https://api.github.com/") {
        return Err("invalid GitHub API URL".into());
    }
    if credential
        .is_some_and(|token| token.is_empty() || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)))
    {
        return Err("invalid GitHub credential".into());
    }
    let mut headers = vec![
        ("User-Agent".into(), "faber-library".into()),
        ("Accept".into(), "application/octet-stream".into()),
    ];
    if let Some(credential) = credential {
        headers.push(("Authorization".into(), format!("Bearer {credential}")));
    }
    let response = transport(url, &headers).map_err(|_| "GitHub request failed".to_string())?;
    if response.body.len() > LIMIT {
        return Err("GitHub response exceeds size limit".into());
    }
    if !(200..300).contains(&response.status) {
        return Err(format!(
            "GitHub request failed (HTTP {}); check repository access and set GH_TOKEN or GITHUB_TOKEN or run gh auth login",
            response.status
        ));
    }
    Ok(response.body)
}

/// Fetch a prebuilt release asset and its `.sha256` companion through injected transports.
///
/// The release is looked up by tag through the API `request`; asset bodies are downloaded
/// through `asset_request`, which must ask for octet-stream content rather than asset metadata.
///
/// # Errors
/// Returns an error for missing assets, malformed metadata, or a checksum mismatch.
pub fn release_asset_using(
    spec: &GithubSpec,
    tag: &str,
    asset: &str,
    mut request: impl FnMut(&str) -> Result<Vec<u8>, String>,
    mut asset_request: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<Vec<u8>, String> {
    if tag.is_empty()
        || tag.len() > 255
        || !tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return Err("invalid release tag".into());
    }
    if asset.contains('/')
        || asset.is_empty()
        || !asset
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return Err("invalid release asset name".into());
    }
    let api = format!("https://api.github.com/repos/{}/{}", spec.owner, spec.repo);
    let metadata = request(&format!("{api}/releases/tags/{tag}"))?;
    let value: serde_json::Value = serde_json::from_slice(&metadata)
        .map_err(|_| "invalid GitHub release metadata".to_string())?;
    let id = |name: &str| -> Result<u64, String> {
        value
            .get("assets")
            .and_then(|a| a.as_array())
            .ok_or("release declares no assets")?
            .iter()
            .find(|entry| entry.get("name").and_then(|n| n.as_str()) == Some(name))
            .and_then(|entry| entry.get("id").and_then(|i| i.as_u64()))
            .ok_or_else(|| format!("release has no asset `{name}`"))
    };
    let binary = asset_request(&format!("{api}/releases/assets/{}", id(asset)?))?;
    let companion = asset_request(&format!(
        "{api}/releases/assets/{}",
        id(&format!("{asset}.sha256"))?
    ))?;
    verify_checksum(&binary, &companion)?;
    Ok(binary)
}

/// Fetch a prebuilt release asset and its `.sha256` companion with the ambient credential.
///
/// Asset bodies are requested as octet-stream through the authenticated API.
///
/// # Errors
/// Returns an error for missing assets, malformed metadata, or a checksum mismatch.
pub fn release_asset(spec: &GithubSpec, tag: &str, asset: &str) -> Result<Vec<u8>, String> {
    release_asset_using(spec, tag, asset, request, request_asset)
}

/// Resolve a GitHub spelling or official shorthand, installing the first available candidate.
///
/// # Errors
/// Returns validation and installation failures. Only missing candidates trigger fallback.
pub fn resolve_and_install(
    input: &str,
    mut install: impl FnMut(&GithubSpec) -> Result<(), String>,
) -> Result<(), String> {
    if input
        .split('@')
        .next()
        .is_some_and(|path| path.contains('/'))
        || input.starts_with("github:")
    {
        return install(&GithubSpec::parse(input)?);
    }
    let (name, reference) = input
        .split_once('@')
        .map_or((input, ""), |(name, r)| (name, r));
    let target = name.strip_prefix("faber-emit-").unwrap_or(name);
    let suffix = if input.contains('@') {
        format!("@{reference}")
    } else {
        String::new()
    };
    let candidates = [
        format!("faberlang/faber-emit/{target}{suffix}"),
        format!("faberlang/faber-emit-{target}{suffix}"),
        format!("faberlang/{name}{suffix}"),
    ];
    for (index, candidate) in candidates.iter().enumerate() {
        let spec = GithubSpec::parse(candidate)?;
        match install(&spec) {
            Ok(()) => return Ok(()),
            Err(error)
                if index < 2
                    && (error.starts_with("GitHub request failed (HTTP 404)")
                        || (index == 0
                            && (error == "workspace member is not declared"
                                || error == "workspace is not declared"))) =>
            {
                continue;
            }
            Err(error) => return Err(error),
        }
    }
    Err("package not found".into())
}
