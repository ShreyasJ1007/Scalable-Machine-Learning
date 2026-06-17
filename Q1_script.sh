#!/bin/bash
# Q1
#SBATCH --time=00:30:00            
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=./Output/Q1_output.txt   

module load Java/17.0.4
module load Anaconda3/2024.02-1

source activate myspark

spark-submit --driver-memory 8g --executor-memory 8g ./Code/Q1_code.py
