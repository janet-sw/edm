#!/bin/bash
#SBATCH -A ees250003p
##SBATCH -p GPU
#SBATCH -p GPU-shared
#SBATCH -J flash
#SBATCH -N 1
##SBATCH --gpus=h100-80:1
#SBATCH --gpus=v100-32:4
#SBATCH --ntasks-per-node=4
##SBATCH --cpus-per-task=7
#SBATCH -t 04:00:00
#SBATCH -o flash-%j.out
#SBATCH -e flash-%j.out

[ -z $JOBID ] && JOBID=$SLURM_JOB_ID
[ -z $JOBSIZE ] && JOBSIZE=$SLURM_JOB_NUM_NODES


#ulimit -n 65536

module load anaconda3
conda activate orbit

export HOSTNAME=$(hostname)
export PYTHONNOUSERSITE=1

export OMP_NUM_THREADS=7
export PYTHONPATH=$PWD/../src:$PYTHONPATH

export ORBIT_USE_DDSTORE=0 ## 1 (enabled) or 0 (disable)

time srun -n $((SLURM_JOB_NUM_NODES*4)) \
python ./edm.py ../configs/edm_8m_bridges.yaml
#python ./ddpm.py ../configs/ddpm_8m.yaml

