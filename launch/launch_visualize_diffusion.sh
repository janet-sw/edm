#!/bin/bash
#SBATCH -A lrn036
#SBATCH -J flash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH -t 00:05:00
#SBATCH -p batch
#SBATCH -o visualize-%j.out
#SBATCH -e visualize-%j.out

[ -z $JOBID ] && JOBID=$SLURM_JOB_ID
[ -z $JOBSIZE ] && JOBSIZE=$SLURM_JOB_NUM_NODES


source ~/miniconda3/etc/profile.d/conda.sh

module load PrgEnv-gnu
module load rocm/7.1.1
module load craype-accel-amd-gfx90a

module unload darshan-runtime

conda activate /lustre/orion/lrn036/world-shared/xf9/torch210

module load libfabric/1.22.0


#source activate /lustre/orion/lrn036/world-shared/xf9/torch27-rocm63
#conda activate /lustre/orion/lrn036/world-shared/xf9/torch26

#export LD_LIBRARY_PATH=/lustre/orion/world-shared/stf218/junqi/climax/rccl-plugin-rocm6/lib/:/opt/rocm-6.2.0/lib:$LD_LIBRARY_PATH

## DDStore and GPTL Timer

export LD_LIBRARY_PATH=/lustre/orion/csc662/world-shared/xf9/RCCL_plugin/lib/:${LD_LIBRARY_PATH}

#export LD_LIBRARY_PATH=/ccs/sw/crusher/amdsw/aws-ofi-nccl/aws-ofi-nccl/lib:$LD_LIBRARY_PATH

echo $LD_LIBRARY_PATH

#export NCCL_DEBUG=info
#export FI_MR_CACHE_MONITOR=kdreg2     # Required to avoid a deadlock.
#export FI_CXI_DEFAULT_CQ_SIZE=131072  # Ask the network stack to allocate additional space to process message completions.
#export FI_CXI_DEFAULT_TX_SIZE=2048    # Ask the network stack to allocate additional space to hold pending outgoing messages.
#export FI_CXI_RX_MATCH_MODE=hybrid    # Allow the network stack to transition to software mode if necessary.

#export NCCL_NET_GDR_LEVEL=3           # Typically improves performance, but remove this setting if you encounter a hang/crash.
#export NCCL_CROSS_NIC=1               # On large systems, this NCCL setting has been found to improve performance
#export NCCL_SOCKET_IFNAME=hsn0        # NCCL/RCCL will use the high speed network to coordinate startup.
#export TORCH_NCCL_HIGH_PRIORITY=1     # Use high priority stream for the NCCL/RCCL Communicator.



export MIOPEN_DISABLE_CACHE=1
export NCCL_PROTO=Simple
export MIOPEN_USER_DB_PATH=/tmp/$JOBID
mkdir -p $MIOPEN_USER_DB_PATH
export HOSTNAME=$(hostname)
export PYTHONNOUSERSITE=1
export MIOPEN_DEBUG_AMD_WINOGRAD_MPASS_WORKSPACE_MAX=-1
export MIOPEN_DEBUG_AMD_MP_BD_WINOGRAD_WORKSPACE_MAX=-1
export MIOPEN_DEBUG_CONV_WINOGRAD=0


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

#time srun -n $((SLURM_JOB_NUM_NODES*8)) python ./visualize_edm.py ../configs/edm_100m_era5.yaml --checkpoint ./checkpoints/bayes-cast/ERA5_1.0_patch_6_130m_param_SSIM092.ckpt --index 0  --variable ERA5_1.0_patch_6_130m_param_SSIM092.ckpt --sigma_min 0.002 --sigma_max 80 --num_steps 70 --rho 7 --n_preds 2


time srun -n $((SLURM_JOB_NUM_NODES*1)) python ./visualize_edm.py ../configs/edm_180m_era5.yaml --checkpoint ./checkpoints/bayes-cast/interm_epoch_73.ckpt --index 0 --data_key ERA5_1 --variable 10m_u_component_of_wind  --sigma_min 0.002 --sigma_max 80 --num_steps 50 --rho 7 --n_preds 1
#time srun -n $((SLURM_JOB_NUM_NODES*8)) python ./visualize_ddpm.py ../configs/ddpm_8m.yaml

