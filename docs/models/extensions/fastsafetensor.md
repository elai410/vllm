Loading model weights with fastsafetensors
===================================================================

Using fastsafetensors library enables loading model weights to GPU memory by leveraging GPU direct storage. See [their GitHub repository](https://github.com/foundation-model-stack/fastsafetensors) for more details.

To enable this feature, use the `--load-format fastsafetensors` command-line argument

Tunable parameters
------------------

You can tune parameters using `--model-loader-extra-config`:

`fastsafetensors_queue_size` sets how many loaded chunks can wait in GPU memory while earlier ones are copied into the model. A chunk is a shard, or part of one for shards over 5 GiB. Peak GPU memory during loading is roughly the model weights plus `2 + fastsafetensors_queue_size` chunks.

- `0` (default): load the next chunk while the current one is being copied.
- `1` or higher: queue that many extra chunks, which can speed up loading but uses more GPU memory.
- `-1`: load one chunk at a time, which uses the least GPU memory.

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --load-format fastsafetensors \
    --model-loader-extra-config '{"fastsafetensors_queue_size": 1}'
```

This replaces the `VLLM_FASTSAFETENSORS_QUEUE_SIZE` environment variable, which is deprecated and will be removed in v0.39.0. If both are set, `fastsafetensors_queue_size` is used.
