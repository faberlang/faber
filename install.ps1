# Faber installer for Windows (PowerShell 5.1+ / PowerShell 7+).
#
# Installs one released binary under <prefix>\toolchains\<version>\bin\faber.exe,
# records the active toolchain in <prefix>\.faber-current, and updates
# <prefix>\bin\faber-full.exe, faber.exe and fsh.exe so `faber update` and
# `faber versions` manage upgrades without requiring Developer Mode or Administrator privileges.
#
# Usage:
#   irm https://raw.githubusercontent.com/faberlang/faber/main/install.ps1 | iex
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/faberlang/faber/main/install.ps1))) -Version 1.38.0

param(
    [string]$Version = $env:FABER_VERSION,
    [string]$Prefix = $(if ($env:FABER_PREFIX) { $env:FABER_PREFIX } else { Join-Path $HOME ".faber" }),
    [string]$BaseUrl = $(if ($env:FABER_BASE_URL) { $env:FABER_BASE_URL } else { "https://github.com/faberlang/releases/releases/download" }),
    [switch]$NoDevice
)

$ErrorActionPreference = "Stop"

$BaseUrl = $BaseUrl.TrimEnd("/")

if (-not $Version) {
    # Query the GitHub Releases API and pick the newest stable `faber-vX.Y.Z` release
    # (mirrors `update.rs::latest_release` and avoids PowerShell 5 vs 7 redirect differences
    # as well as non-compiler `/releases/latest` tags like `faber-emit-*`).
    if ($BaseUrl -match "^https?://github\.com/([^/]+/[^/]+)/releases/download$") {
        $RepoSlug = $Matches[1]
    } else {
        $RepoSlug = "faberlang/releases"
    }
    $ApiUrl = "https://api.github.com/repos/$RepoSlug/releases?per_page=100"
    $Headers = @{
        "Accept"     = "application/vnd.github+json"
        "User-Agent" = "faber-installer"
    }
    if ($env:GITHUB_TOKEN) {
        $Headers["Authorization"] = "Bearer $($env:GITHUB_TOKEN)"
    } elseif ($env:GH_TOKEN) {
        $Headers["Authorization"] = "Bearer $($env:GH_TOKEN)"
    }
    $Releases = Invoke-RestMethod -Uri $ApiUrl -Headers $Headers
    $StableVersions = foreach ($Rel in $Releases) {
        if (-not $Rel.draft -and -not $Rel.prerelease -and $Rel.tag_name -match "^faber-v([0-9]+\.[0-9]+\.[0-9]+)$") {
            [PSCustomObject]@{
                Parsed = [version]$Matches[1]
                Raw    = $Matches[1]
            }
        }
    }
    $Best = $StableVersions | Sort-Object -Property Parsed -Descending | Select-Object -First 1
    if (-not $Best) {
        throw "Cannot find a stable faber-v* release at $ApiUrl; pass -Version X.Y.Z"
    }
    $Version = $Best.Raw
}

$Version = $Version.TrimStart("v")
if ($Version -notmatch "^[0-9]+\.[0-9]+\.[0-9]+") {
    throw "-Version must look like 1.38.0 (got $Version)"
}

$arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant()
switch ($arch) {
    "x64"   { $Triple = "x86_64-pc-windows-msvc" }
    "arm64" { $Triple = "aarch64-pc-windows-msvc" }
    default { throw "No published faber binary for Windows $arch; supported: x64, arm64" }
}

$Archive = "faber-v$Version-$Triple.tar.gz"
$Url = "$BaseUrl/faber-v$Version/$Archive"
$ChecksumUrl = "$Url.sha256"

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("faber-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
    $ToolchainDir = Join-Path (Join-Path $Prefix "toolchains") $Version
    $ToolchainBinDir = Join-Path $ToolchainDir "bin"
    Write-Host "faber install — $Version ($Triple)"
    Write-Host "  toolchain: $ToolchainDir"
    Write-Host "  download:  $Url"

    $ArchivePath = Join-Path $TmpDir $Archive
    $ChecksumPath = Join-Path $TmpDir "$Archive.sha256"

    Invoke-WebRequest -Uri $Url -OutFile $ArchivePath -UseBasicParsing
    Invoke-WebRequest -Uri $ChecksumUrl -OutFile $ChecksumPath -UseBasicParsing

    $ExpectedHash = ((Get-Content -Path $ChecksumPath -Raw).Trim() -split "\s+")[0].ToLowerInvariant()
    $ActualHash = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ExpectedHash -ne $ActualHash) {
        throw "SHA-256 mismatch for $Archive (expected $ExpectedHash, got $ActualHash)"
    }

    & tar.exe -xzf $ArchivePath -C $TmpDir
    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe failed extracting $Archive"
    }

    $ExtractedExe = Join-Path $TmpDir "bin\faber.exe"
    if (-not (Test-Path $ExtractedExe)) {
        $ExtractedExe = Join-Path $TmpDir "bin\faber"
    }
    if (-not (Test-Path $ExtractedExe)) {
        throw "Release archive does not contain bin/faber.exe"
    }

    $BinDir = Join-Path $Prefix "bin"
    $FullMarker = Join-Path $BinDir ".faber-full-managed"
    if ((Test-Path (Join-Path $BinDir "faber-full.exe")) -and -not (Test-Path $FullMarker -PathType Leaf)) {
        throw "Refusing to replace an unmanaged faber-full.exe"
    }
    New-Item -ItemType Directory -Path $ToolchainBinDir -Force | Out-Null
    New-Item -ItemType Directory -Path $BinDir -Force | Out-Null

    $ToolchainFaber = Join-Path $ToolchainBinDir "faber.exe"
    $ToolchainFsh = Join-Path $ToolchainBinDir "fsh.exe"
    Copy-Item -Path $ExtractedExe -Destination $ToolchainFaber -Force
    Copy-Item -Path $ToolchainFaber -Destination $ToolchainFsh -Force

    Set-Content -Path (Join-Path $Prefix ".faber-current") -Value "toolchains/$Version" -NoNewline

    foreach ($Slot in @("faber-full.exe", "faber.exe", "fsh.exe")) {
        $SlotPath = Join-Path $BinDir $Slot
        $OldPath = Join-Path $BinDir "$Slot.old"
        if (Test-Path $OldPath) { Remove-Item -Path $OldPath -Force -ErrorAction SilentlyContinue }
        if (Test-Path $SlotPath) { Move-Item -Path $SlotPath -Destination $OldPath -Force -ErrorAction SilentlyContinue }
        Copy-Item -Path $ToolchainFaber -Destination $SlotPath -Force
        if (Test-Path $OldPath) { Remove-Item -Path $OldPath -Force -ErrorAction SilentlyContinue }
    }

    Set-Content -Path $FullMarker -Value "managed" -NoNewline
    Set-Content -Path (Join-Path $BinDir ".faber-active") -Value $Version -NoNewline

    $FaberExe = Join-Path $BinDir "faber.exe"
    if (-not $NoDevice) {
        try {
            & $FaberExe library install @faberlang/faber-device-runtime
        } catch {
            Write-Warning "No compatible @faberlang/faber-device-runtime published for faber $Version; skipping device runtime plugin."
        }
    }

    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath) { $UserPath = "" }
    $PathEntries = $UserPath -split ";" | Where-Object { $_ }
    if ($PathEntries -notcontains $BinDir) {
        $NewUserPath = if ($UserPath) { "$BinDir;$UserPath" } else { $BinDir }
        [Environment]::SetEnvironmentVariable("Path", $NewUserPath, "User")
        $env:Path = "$BinDir;$env:Path"
        Write-Host "added to user PATH: $BinDir"
    }

    Write-Host "installed $ToolchainFaber"
    Write-Host "active:    $FaberExe (toolchains/$Version)"
    & $FaberExe --version
} finally {
    if (Test-Path $TmpDir) {
        Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
