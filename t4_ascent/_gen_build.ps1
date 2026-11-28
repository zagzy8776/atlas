$ErrorActionPreference = 'Continue'
$root = 'e:\realssabot-main (1)\realssabot-main'
Set-Location "$root\t4_ascent"
Remove-Item _gen_build_done.txt -ErrorAction SilentlyContinue
cargo build --release *> _gen_build_err.txt
Set-Location $root
cargo build --release --bin export_vocab *> t4_ascent\_ev_build_err.txt
"done" | Out-File -Encoding utf8 t4_ascent\_gen_build_done.txt
