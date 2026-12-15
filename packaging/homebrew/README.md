# Homebrew

The install surface is the `faberlang/homebrew-tap` repository
(`brew install faberlang/tap/faber`). Its only formula, `Formula/faber.rb`,
installs `bin/faber` from the published release archives.

The release workflow (`.github/workflows/release-faber.yml`, job `tap`)
regenerates the formula from the release's checksum files with
`scripta/homebrew-formula` and pushes it. Never edit the formula by hand: the
next release overwrites it.
