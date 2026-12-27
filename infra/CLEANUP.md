# Phase 9 cleanup plan

Documents how the Phase 9 cloud footprint is verified and torn down.
Real teardown happens in **Phase 13**; this plan is written now so the
exit criteria ("verified cleanup plan") is met and nobody improvises
under pressure later.

## What exists in AWS (created via Terraform, applied 2026-12-27)

| Resource | Name / value | Notes |
|---|---|---|
| S3 bucket | `graphshield-data-405912451555` | region `ap-south-1` (Mumbai) |
| Versioning | Enabled | every object keeps old versions |
| Default encryption | AES256 (SSE-S3) | all objects encrypted at rest |
| Block Public Access | all four switches on | bucket/objects unreachable publicly |
| Tags | `Project=graphshield`, `ManagedBy=terraform`, `Phase=9` | used for audit + cost tracking |

Contents (uploaded outside Terraform, via `aws s3 sync`):

- `datasets/v1/generated/...` — raw, labels, processed, splits, manifest
- `artifacts/v1/...` — data quality report, run logs

Expected ongoing cost of an empty-or-tiny bucket: **~$0** (tens of MiB of
storage is fractions of a cent per month). The real spend risk is Phases
10–12 (SageMaker compute, hourly billing); a **$5/month budget alarm with
email alerts at 80%/100%** is configured in the Billing console.

## How to tear down (Phase 13)

1. **Export anything still needed** (belt and suspenders):

   ```powershell
   aws s3 sync "s3://graphshield-data-405912451555" ".\export-backup\"
   ```

2. **Preview the destruction — read it, do not skip:**

   ```powershell
   cd infra
   terraform plan -destroy
   ```

   Expected: `Plan: 0 to add, 0 to change, 4 to destroy.` If anything
   else appears, stop and investigate before proceeding.

3. **Apply the destroy** (human-approved, same gate as every other
   cloud change):

   ```powershell
   terraform apply   # type "yes"
   ```

4. **Expect a failure at the bucket** — by design. `force_destroy` is
   `false`, and versioning means deleted objects leave old versions and
   delete markers behind, so AWS refuses to delete a non-empty bucket.
   This is a safety feature (no silent data loss), not a bug.

5. **Empty the bucket only after the step-1 backup is verified**, then
   re-run the destroy:

   ```powershell
   aws s3 rm "s3://graphshield-data-405912451555" --recursive
   ```

   With versioning enabled this removes current versions and delete
   markers; if any old versions remain and the destroy still fails,
   purge them via the console (bucket → List versions → delete all
   versions + delete markers) or `aws s3api list-object-versions` +
   batch delete. Only do this once the export backup is confirmed.

6. **Verify cleanup** (trust, but verify):

   - Console → S3 → region **ap-south-1**: bucket list contains no
     `graphshield-*` bucket.
   - Console → Billing → CloudWatch: no new charges attributable to
     this project.
   - `aws s3 ls` on the bucket URL should return `NoSuchBucket`.

7. **Optional hardening afterwards:** delete the `graphshield-cli` IAM
   access key in IAM if no later phase needs it (keys are long-lived
   credentials; unused ones should not exist).

## Rules that never change

- Terraform is **plan-first**: no cloud change without reading a plan.
- **Apply/destroy is always a human decision** (the person types `yes`).
- Credentials live only in `~/.aws/`; never in `.tf` files or git.
- Nothing in this project holds real customer data — synthetic only.