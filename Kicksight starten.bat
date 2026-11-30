@echo off
chcp 65001 >nul
title Kicksight
rem Kicksight-Ordner finden: zuerst neben dieser Datei, dann an den ueblichen Orten
set "KS=%~dp0"
if exist "%KS%.venv\Scripts\python.exe" goto found
for %%D in ("%USERPROFILE%\Documents\Kicksight" "%USERPROFILE%\OneDrive\Dokumente\Kicksight" "%USERPROFILE%\OneDrive\Documents\Kicksight" "%OneDrive%\Dokumente\Kicksight" "%OneDrive%\Documents\Kicksight") do (
    if exist "%%~D\.venv\Scripts\python.exe" (
        set "KS=%%~D\"
        goto found
    )
)
:found
cd /d "%KS%"

echo.
echo  ==========================================
echo    KICKSIGHT - Fussball-Videoanalyse
echo  ==========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo  Fehler: Die Kicksight-Einrichtung wurde nicht gefunden.
    echo  Gesucht in: %KS%
    echo  und in Dokumente\Kicksight sowie OneDrive\Dokumente\Kicksight.
    echo  Bitte ein Foto von diesem Fenster an Claude schicken.
    pause
    exit /b 1
)
echo  Kicksight-Ordner: %CD%

call ".venv\Scripts\activate.bat"

echo  Suche nach Updates ...
git pull --quiet
pip install --quiet --disable-pip-version-check -e . >nul 2>&1
echo  Fertig.
echo.

python -m kicksight.starter

echo.
pause
