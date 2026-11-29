@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Kicksight

echo.
echo  ==========================================
echo    KICKSIGHT - Fussball-Videoanalyse
echo  ==========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo  Fehler: Kicksight ist noch nicht eingerichtet.
    echo  Bitte zuerst die Einrichtung aus der README machen.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

echo  Suche nach Updates ...
git pull --quiet
pip install --quiet --disable-pip-version-check -e . >nul 2>&1
echo  Fertig.
echo.

set /p LINK=" YouTube-Link einfuegen (Rechtsklick) und Enter druecken: "
if "%LINK%"=="" (
    echo  Kein Link eingegeben.
    pause
    exit /b 1
)

echo.
echo  Analyse laeuft. Das kann einige Minuten dauern ...
echo.
kicksight analyse "%LINK%" --max-seconds 90 --debug

echo.
echo  Fertig! Der Ergebnis-Ordner wird jetzt geoeffnet.
start "" "%~dp0output"
pause
