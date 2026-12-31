# GLM-5.4 on blackwells1

From the Mac's `ansible` directory, run these plays in order on the existing
Docker/CDI host and installed persistent Hermes gateway.

```sh
./run glm54.yml
./run hermes-glm54.yml
```

The first play uses only blackwells1. The second also runs on localhost to
verify the existing Desktop tunnel and registration. Keep the Mac's selected
connection and profile. The play updates the remote `default` and
`marine-robotics` profiles and their auxiliary model routes, leaving their
workspaces, chats and the Mac's local model unchanged. Run it with an idle or
stopped gateway. The regular `hermes-remote.yml` selects Mistral.

## Weights and runtime

* Download [Z.ai's block-FP8 checkpoint](https://huggingface.co/zai-org/GLM-5.4-FP8/tree/71be587564e3239426c8e2aa674a4aae3b70006b)
  into `/srv/glm54/model`. Allow 705 GiB for weights, 32 GiB of free space
  after download and room for the SGLang image. The downloader resumes partial
  files and verifies Git blob hashes, LFS SHA-256 hashes and the shard index.
* SGLang converts the routed experts to NVFP4 during loading using
  `modelopt_fp4`. This is a lossy conversion of the official source. The
  checkpoint remains unchanged. The API exposes `GLM-5.4-ModelOpt-NVFP4`.
* Three pipeline stages use two GPUs for the first 26 layers, four for the
  28 layers that run twice, and two for the final 24 layers. Each stage
  holds its own FP8 KV cache. The default target is 1,048,576 tokens for
  one active request. To change the limit, pass the same
  `-e glm54_context_length=524288` to both plays.
* The image pins the amd64 SGLang GLM-5.4 release and applies the SM120
  [sparse attention changes](https://github.com/JustinTong0323/sglang/pull/52).
  It uses unfused PyTorch top-k, single-stream indexing and eager execution
  to avoid the [reported divergence beyond 2,048 tokens](https://github.com/JustinTong0323/sglang/pull/52#issuecomment-8209099869).
  Verify long prompts after engine changes.

## Operation

Use `./run glm54.yml --tags snapshot` to stage the checkpoint while another
service is running. The full play requires all eight GPUs and loopback port
8001 to be free for a new launch. It refuses to evict other GPU processes.
Stop competing services separately before switching. A two-host Kimi session
can automatically restore earlier Mistral services on exit. Check both
hosts after stopping Kimi. After authenticated GLM readiness the play disables
the old Mistral units at boot on blackwells1.

Check `systemctl status glm54.service` and `journalctl -u glm54.service`.
The API listens on `http://127.0.0.1:8001/v1`. The key stays on the server in
`/etc/glm54/api-key` and the private remote profile environments. To release
the GPUs permanently, stop and disable `glm54.service` on blackwells1.
