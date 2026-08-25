@echo off
REM ===================================================================
REM  RemixLab - installation de base (Windows)
REM  Cree un environnement Python isole et installe le necessaire pour
REM  l'analyse, le rearrangement, les effets et l'interface web.
REM ===================================================================
setlocal
cd /d "%~dp0"

echo.
echo  RemixLab - installation
echo  =======================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] Python est introuvable.
    echo          Installe Python 3.11 depuis python.org en cochant
    echo          "Add Python to PATH", puis relance ce script.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/4] Creation de l'environnement virtuel .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERREUR] Creation de l'environnement impossible.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Environnement .venv deja present.
)

call .venv\Scripts\activate.bat

echo [2/4] Mise a jour de pip ...
python -m pip install --upgrade pip --quiet

echo [3/4] Installation des dependances (quelques minutes) ...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERREUR] L'installation des dependances a echoue.
    pause
    exit /b 1
)

echo [4/4] Verification de ffmpeg ...
where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo.
    echo  [!] ffmpeg est absent. Il sert a lire les .m4a/.aac et a exporter
    echo      en mp3. Installe-le avec :
    echo          winget install Gyan.FFmpeg
    echo      puis rouvre une invite de commandes.
) else (
    echo      ffmpeg present.
)

echo.
echo  Installation terminee.
echo.
echo    run.bat              lance l'interface web
echo    install_stems.bat    ajoute la separation de stems (Demucs)
echo    install_remix.bat    ajoute le remix generatif (ACE-Step)
echo.
pause
