@echo off
REM  Lance l'interface web de RemixLab sur http://127.0.0.1:7860
setlocal
cd /d "%~dp0"

if not exist ".venv" (
    echo [ERREUR] Environnement absent. Lance install.bat d'abord.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
python app.py

REM  Si la fenetre se ferme aussitot, c'est qu'une erreur s'affiche trop vite :
REM  ouvre une invite de commandes ici et lance "run.bat" pour la lire.
pause
