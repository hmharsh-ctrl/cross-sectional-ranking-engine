# infra/ - AWS design (written, not deployed)

| Local tool (agent_pipeline.py)          | AWS service in this folder                                   |
|-----------------------------------------|--------------------------------------------------------------|
| `ingest_prices`, `dq_checks`            | Lambda `IngestFn`, `DqFn` -> S3 raw (versioned, KMS)         |
| `build_features`                        | Glue job `glue_features_job.py` -> S3 curated `features_pit/` |
| `validate_pit`                          | Lambda `PitFn` (runs the same truncated-rebuild test)        |
| `score_universe`                        | SageMaker Processing job (container image you supply)        |
| `compute_ic_report`                     | Lambda `IcFn`                                                |
| `pii_scan`, model card, lineage, audit  | Lambda `ComplianceFn` (+ CloudTrail with log-file validation, S3 Object Lock bucket) |
| human approval before `publish_scores`  | Step Functions `waitForTaskToken` via SNS e-mail             |
| daily run                               | EventBridge rule -> Step Functions state machine             |

Least privilege: Glue can only read raw and write `features_pit/`; Lambdas cannot delete anything; SageMaker can
only write `scores/`; nobody except the account admin touches the KMS key policy.

Before any deployment: `pip install cfn-lint && cfn-lint infra/cloudformation.yaml`, review the IAM statements,
upload the Lambda zip, the Glue script and `state_machine.asl.json` to the CodeBucket, then
`aws cloudformation deploy --template-file infra/cloudformation.yaml --stack-name af-dev --capabilities CAPABILITY_IAM --parameter-overrides CodeBucket=... ApproverEmail=... ScoringImageUri=...`.
The Lambda handler modules (`ingest.py`, ...) are thin wrappers around the functions in `agent_pipeline.py` and are NOT written yet.