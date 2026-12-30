$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:V222_PROJECT='v222_project'
$env:PYTHONUTF8='1'
$env:V219_NO_STAGE1_SEED='1'
$movie=@(Get-Item "$HOME/Videos/4K Video Downloader+/I Acted*.mp4")
if ($movie.Count -ne 1) { throw "Expected one matching movie" }
Import-Csv v222_inputs.csv | ForEach-Object {
 if ((Get-FileHash -LiteralPath $_.Path).Hash -ne $_.Hash) {throw "Reviewed input changed: $($_.Path)"}
}
.\.venv\Scripts\python.exe -u khmer_dub_pro_v22_2_hybrid.py --movie $movie[0].FullName --duration 300 --rotate 270 --brand promelody --speech-style day2day --output-dir "$PWD\KhmerDub_Output\V22.2"
exit $LASTEXITCODE
