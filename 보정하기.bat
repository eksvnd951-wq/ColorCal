@echo off
rem Drop photo folders onto this file: tidies each folder (night photos to _night, ORF/JPG into their own folders),
rem then calibrates the day ORF photos without UI and opens report.html.
rem (ASCII only on purpose: non-ASCII text can break cmd.exe batch parsing.)
cd /d "%~dp0"
python -m chartcal %* --plant --organize --open
echo.
pause
