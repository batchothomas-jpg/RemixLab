@echo off
REM ===================================================================
REM  RemixLab - remix generatif local (ACE-Step)
REM
REM  A lire avant de lancer :
REM  ACE-Step ne sait utiliser que CUDA, Metal ou le CPU. DirectML n'est
REM  pas supporte. Sur une Radeon RX 7700/7800, le calcul se fera donc
REM  sur le processeur : comptez 5 a 15 minutes par minute d'audio.
REM  C'est utilisable pour un extrait de 30-60 s, penible au-dela.
REM
REM  Pour un aller-retour rapide, ouvre plutot :
REM      colab\remixlab_gpu.ipynb
REM  sur https://colab.research.google.com (GPU gratuit, quelques secondes).
REM ===================================================================
setlocal
cd /d "%~dp0"

if not exist ".venv" (
    echo [ERREUR] Lance d'abord install.bat.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat

echo.
echo  Cette installation telecharge environ 6 Go (PyTorch + modele).
echo  Le modele ACE-Step fait 3,5 Go et se met en cache dans
echo    %%USERPROFILE%%\.cache\ace-step\checkpoints
echo.
set /p GO="Continuer ? [o/N] : "
if /i not "%GO%"=="o" (
    echo Annule.
    pause
    exit /b 0
)

where git >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] git est introuvable. Installe-le :
    echo          winget install Git.Git
    pause
    exit /b 1
)

if not exist "ACE-Step" (
    echo.
    echo  Recuperation d'ACE-Step ...
    git clone --depth 1 https://github.com/ace-step/ACE-Step.git
    if errorlevel 1 (
        echo [ERREUR] Le clone a echoue.
        pause
        exit /b 1
    )
)

echo.
echo  Installation de PyTorch CPU ...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

echo.
echo  Installation d'ACE-Step ...
pip install -e ./ACE-Step
if errorlevel 1 (
    echo [ERREUR] Installation d'ACE-Step echouee.
    pause
    exit /b 1
)

REM ACE-Step demande diffusers>=0.33.0 sans plafond : pip prend la derniere,
REM qui embarque un module (attention_dispatch) exigeant une API torch plus
REM recente que le torch 2.4.1 impose par torch-directml. On repasse donc a
REM la version que ACE-Step visait a l'origine.
echo.
echo  Fixation de diffusers en version compatible ...
pip install diffusers==0.33.0

echo.
python cli.py hardware

echo.
echo  Termine. Premier essai conseille sur un extrait court :
echo.
echo    python cli.py plan mon_instru.wav "A" -o court.wav
echo    python cli.py generate court.wav --preset lofi --steps 20
echo.
pause
