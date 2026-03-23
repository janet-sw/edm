#!/bin/bash
#SBATCH -A csc662
#SBATCH -J flash
#SBATCH --nodes=2
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -t 01:40:00
#SBATCH -q debug
#SBATCH -o log/flash-%j.out
#SBATCH -e log/flash-%j.out
#SBATCH --network=disable_rdzv_get,single_node_vni

[ -z $JOBID ] && JOBID=$SLURM_JOB_ID
[ -z $JOBSIZE ] && JOBSIZE=$SLURM_JOB_NUM_NODES


#ulimit -n 65536



source /lustre/orion/csc662/proj-shared/janet/miniconda3/etc/profile.d/conda.sh


module load PrgEnv-gnu
module load rocm/7.1.1
module load craype-accel-amd-gfx90a

#module unload darshan-runtime
module unload libfabric
conda activate orbit_main


module load cray-mpich/8.1.31
module load libfabric/1.22.0



export PLUGIN_PATH=/ccs/sw/crusher/amdsw/aws-ofi-nccl/aws-ofi-nccl
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${PLUGIN_PATH}/lib



echo $LD_LIBRARY_PATH

#export NCCL_DEBUG=info

export FI_MR_CACHE_MONITOR=kdreg2     # Required to avoid a deadlock.
export FI_CXI_DEFAULT_CQ_SIZE=131072  # Ask the network stack to allocate additional space to process message completions.
export FI_CXI_DEFAULT_TX_SIZE=2048    # Ask the network stack to allocate additional space to hold pending outgoing messages.
export FI_CXI_RX_MATCH_MODE=hybrid    # Allow the network stack to transition to software mode if necessary.

export NCCL_NET_PLUGIN=${PLUGIN_PATH}/lib/librccl-net.so
export NCCL_NET_GDR_LEVEL="PHB"       # Typically improves performance, but remove this setting if you encounter a hang/crash.
export NCCL_CROSS_NIC=1               # On large systems, this NCCL setting has been found to improve performance
export NCCL_SOCKET_IFNAME=hsn0        # NCCL/RCCL will use the high speed network to coordinate startup.
export TORCH_NCCL_HIGH_PRIORITY=1     # Use high priority stream for the NCCL/RCCL Communicator.
export GPU_MAX_HW_QUEUES=2

# export NCCL_NET="AWS Libfabric"

export FI_CXI_RDV_PROTO=alt_read

export FI_CXI_DISABLE_HOST_REGISTER=1
export HSA_FORCE_FINE_GRAIN_PCIE=1


# The following have been found to help avoid hangs, but are not yet
# documented elsewhere
export FI_CXI_RDZV_EAGER_SIZE=0
export FI_CXI_RDZV_GET_MIN=0
export FI_CXI_RDZV_THRESHOLD=0
 

export MIOPEN_DISABLE_CACHE=1
# export NCCL_PROTO=Simple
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


#time srun -n $((SLURM_JOB_NUM_NODES*8)) \
#python ./intermediate_downscaling.py ../configs/interm_8m_ft.yaml



#time srun -n $((SLURM_JOB_NUM_NODES*8)) \
#python ./train_edm.py ../configs/edm_8m_HRRR.yaml



#time srun -n $((SLURM_JOB_NUM_NODES*8)) \
#python ./train_edm.py ../configs/edm_8m_era5.yaml


#time srun -n $((SLURM_JOB_NUM_NODES*8)) \
#python ./train_edm.py ../configs/edm_180m_HRRR_small_data.yaml



time srun -n $((SLURM_JOB_NUM_NODES*8)) \
python /ccs/home/janetw/diffusion/edm/launch/train_edm.py /ccs/home/janetw/diffusion/edm/configs/edm_8m_era5.yaml



#time srun -n $((SLURM_JOB_NUM_NODES*8)) \
#python ./train_edm.py ../configs/edm_500m_HRRR_small_data.yaml

