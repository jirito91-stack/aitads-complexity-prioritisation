@echo off
setlocal
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
    echo Virtual environment not found. Run install_requirements.bat first.
    pause
    exit /b 1
)
set PY=.venv\Scripts\python.exe -X utf8

if not exist dataset\alerts_csv\fox_alerts.txt (
    echo Extracting dataset...
    powershell -NoProfile -Command "Expand-Archive -Force 'dataset\alerts_csv.zip' 'dataset'"
)

for %%S in (
    stage1_build_schema
    stage2_interarrival
    stage2_phase_timeline
    stage2_build_windows
    stage3_signature_mapping
    stage3_label_context
    stage4_build_features
    stage5_train_evaluate
    stage5_robustness
    stage5_wilcoxon_all_metrics
) do (
    echo.
    echo ===== %%S =====
    %PY% src\%%S.py || goto :error
)

for %%C in (fox wheeler wilson) do (
    echo.
    echo ===== stage6_routing_demo --scenario %%C =====
    %PY% src\stage6_routing_demo.py --scenario %%C || goto :error
)

for %%S in (stage7_report_figures stage7_feature_importance) do (
    echo.
    echo ===== %%S =====
    %PY% src\%%S.py || goto :error
)

echo.
echo All stages completed. Outputs are in the data and results folders.
pause
exit /b 0

:error
echo.
echo A stage failed. See the error above.
pause
exit /b 1
