#!/bin/bash
#SBATCH -A ees250003p
#SBATCH -p GPU-shared
##SBATCH -p GPU
#SBATCH -J visualize
#SBATCH -N 1
#SBATCH --gpus=v100-32:4
#SBATCH --ntasks-per-node=4
##SBATCH --cpus-per-task=7
#SBATCH -t 00:10:00
#SBATCH -o visualize-%j.out
#SBATCH -e visualize-%j.out

[ -z $JOBID ] && JOBID=$SLURM_JOB_ID
[ -z $JOBSIZE ] && JOBSIZE=$SLURM_JOB_NUM_NODES


module load anaconda3
conda activate bayes-cast

export HOSTNAME=$(hostname)
export PYTHONNOUSERSITE=1

export OMP_NUM_THREADS=7
export PYTHONPATH=$PWD/../src:$PYTHONPATH

export ORBIT_USE_DDSTORE=0 ## 1 (enabled) or 0 (disable)

export LD_PRELOAD=/lib64/libgcc_s.so.1:/usr/lib64/libstdc++.so.6

# Visualization command examples:
# 1. Use checkpoint path from config file (default):
# time srun -n $((SLURM_JOB_NUM_NODES*8)) python ./visualize.py ../configs/interm_8m_ft.yaml

# 2. Override with custom checkpoint path:
# time srun -n $((SLURM_JOB_NUM_NODES*8)) python ./visualize.py ../configs/interm_8m_ft.yaml --checkpoint /path/to/custom/checkpoint.ckpt

# 3. With additional options (index, variable, etc.):
# time srun -n $((SLURM_JOB_NUM_NODES*8)) python ./visualize.py ../configs/interm_8m_ft.yaml --checkpoint /path/to/custom/checkpoint.ckpt --index 10 --variable 2m_temperature_max

#time srun -n $((SLURM_JOB_NUM_NODES*4)) python ./visualize_edm.py ../configs/edm_8m_bridges.yaml --checkpoint /ocean/projects/ees250003p/ilyngaas/ORBIT-2/examples/checkpoints/climate_24hr/interm_epoch_61.ckpt --variable total_precipitation_24hr
time srun -n $((SLURM_JOB_NUM_NODES*4)) python ./visualize_edm.py ../configs/edm_8m_era5_bridges.yaml --checkpoint /ocean/projects/ees250003p/shared/interm_epoch_419.ckpt --variable 10m_u_component_of_wind
#time srun -n $((SLURM_JOB_NUM_NODES*8)) python ./visualize_ddpm.py ../configs/ddpm_8m.yaml

