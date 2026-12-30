#this script runs all python scripts in the code folder in order for a complete reproduction of results
# this script might not run properly if R is not installed or R scripts api is not configured
# in that run the codes one by one manually
import os
import subprocess

#get the current script directory
script_dir = os.path.dirname(os.path.abspath(__file__))

# Run the scripts in order

# first run 01_variables_creator.py
subprocess.run(['python3', os.path.join(script_dir, 'code', '01_variables_creator.py')], check=True)

# second run 02_Elastic_net.py
subprocess.run(['python3', os.path.join(script_dir, 'code', '02_Elastic_net.py')], check=True)

# third run the r script 03_MRF.r
subprocess.run(['Rscript', os.path.join(script_dir, 'code', '03_MRF.r')], check=True)

#prepare data for BVAR by running 04_0create_variablesforBVAR.py
subprocess.run(['python3', os.path.join(script_dir, 'code', '04_0create_variablesforBVAR.py')], check=True)
# create differenced data by running 04_1_create_differenced_data.py
subprocess.run(['python3', os.path.join(script_dir, 'code', '04_1_create_differenced_data.py')], check=True)

# run the R script 04_BVAR.r
subprocess.run(['Rscript', os.path.join(script_dir, 'code', '04_BVAR.r')], check=True)

# run the Python script 05_visualize.py
subprocess.run(['python3', os.path.join(script_dir, 'code', '05_visualize.py')], check=True)

# run python 06_metrics_calculator.py
subprocess.run(['python3', os.path.join(script_dir, 'code', '06_metrics_calculator.py')], check=True)

# run the Python script 07_Elastic_net_COVID_check.py
subprocess.run(['python3', os.path.join(script_dir, 'code', '07_Elastic_net_COVID_check.py')], check=True)

#run the R script 08_MRF_COVID_check.r
subprocess.run(['Rscript', os.path.join(script_dir, 'code', '08_MRF_COVID_check.r')], check=True)

# run the R script 09_BVAR_COVID_check.r
subprocess.run(['Rscript', os.path.join(script_dir, 'code', '09_BVAR_COVID_check.r')], check=True)

# run the Python script 10_visualize_COVID.py
subprocess.run(['python3', os.path.join(script_dir, 'code', '10_visualize_COVID.py')], check=True)

# compare the models with simple benchmark forecasts (main and COVID test periods)
subprocess.run(['python3', os.path.join(script_dir, 'code', '11_benchmarks.py')], check=True)
