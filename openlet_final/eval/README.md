# Evaluation client files

- `run_remote_eval.py`: client-side JPEG sidecar used only for remote diagnostics; not part of the submission image.
- `serve_jpeg.py`: policy-server sidecar that decodes JPEG observations. Point `OPENLET_LETOOLS` at your LeTools-Learning checkout.
- `task1_client_1ep.yaml`: one-episode asynchronous client config (used for the LET baseline).
- `task1_client_1ep_sync.yaml` / `task1_client_1ep_sync_latest.yaml`: synchronous client configs with no prefetch (used for the 40k h=25/h=50 diagnostics).
- `task1_client_10ep.yaml`: ten-episode client config template.
- `check_submission_docker.sh`: pre-submission Docker checks; paths in comments/output have been sanitized.

The remote setup used an SSH tunnel to a cloud GPU. Host details and credentials are intentionally omitted. For a submission-relevant measurement, run the policy inside the same container as the simulator and do not compare remote latency directly with local deployment timing.
