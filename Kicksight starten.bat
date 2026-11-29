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
set "LIMIT="
set "KURZ="
echo  Enter = ganzes Spiel analysieren (empfohlen)
echo  T + Enter = nur kurzer Test mit den ersten 2 Minuten
set /p KURZ=" Deine Wahl: "
if /i "%KURZ%"=="t" set "LIMIT=--max-seconds 120"

echo.
echo  Analyse laeuft. Beim ganzen Video kann das 30-60 Minuten dauern ...
echo.
kicksight analyse "%LINK%" %LIMIT% --debug

echo.
echo  Fertig! Der Ergebnis-Ordner wird jetzt geoeffnet.
start "" "%~dp0output"
pause
