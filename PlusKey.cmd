@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $s=Read-Host 'Paste the tested paid Gemini key for Original Plus only (hidden)' -AsSecureString; if($s.Length -lt 24){throw 'Incomplete key'}; $s | ConvertFrom-SecureString | Set-Content -Encoding ASCII -LiteralPath ($env:LOCALAPPDATA+'\V222Plus40.dpapi'); Write-Host 'Saved encrypted for this Windows user. No movie started.'"
pause
