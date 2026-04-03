$env:CUDA_VISIBLE_DEVICES = "0"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

python -X utf8 .\train_qwen3_4b_lora.py `
  --model_name_or_path Qwen/Qwen3-4B `
  --train_file .\profile_generation_2026-03-26.sft.train.messages.jsonl `
  --eval_file .\profile_generation_2026-03-26.sft.val.messages.jsonl `
  --output_dir .\outputs\qwen3-4b-lora-profile-sft `
  --max_length 12288 `
  --per_device_train_batch_size 1 `
  --per_device_eval_batch_size 1 `
  --gradient_accumulation_steps 16 `
  --num_train_epochs 3 `
  --learning_rate 1e-4 `
  --weight_decay 0.01 `
  --warmup_ratio 0.03 `
  --lora_r 16 `
  --lora_alpha 32 `
  --lora_dropout 0.05 `
  --target_modules all-linear `
  --attn_implementation auto `
  --dataloader_num_workers 2 `
  --save_only_model
