@echo off
REM Activate virtual environment if needed
IF EXIST ".venv\Scripts\Activate.ps1" (
    powershell -ExecutionPolicy Bypass -Command "& '.\.venv\Scripts\Activate.ps1'"
)

REM Ensure model is trained
if not exist "models\fake_news_model.pkl" (
    echo Model not found, training model now...
    python src/train.py
)

echo Running Fake News Detector CLI...
set /p USERINPUT=Enter news text: 
python app.py -t "%USERINPUT%"
pause