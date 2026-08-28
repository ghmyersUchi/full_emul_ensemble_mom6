mkdir -p logs
jidEns=$(sbatch -M c5 --array=0-49 run_stage1.slurm | awk '{print $4}')
sbatch -M c5 --array=0-49 --dependency=aftercorr:$jidEns run_stage2.slurm
