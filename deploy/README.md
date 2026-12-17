# The deployment

A pull request into main runs lint, the tests and a build of the Docker image. A merge into main also runs the paid AI tests,
pushes the image to ECR and tells the server to update. The server pulls the commit, waits up to 30 minutes until nobody
listens, starts the new version, and goes back to the last good one when the health check fails.

| file | what it does |
|---|---|
| `.github/workflows/ci.yml` | the pipeline |
| `Dockerfile.api` | the image: the page and the API, without music, data or keys |
| `deploy/update.sh` | on the server, one update with the way back |
| `deploy/compose.yml`, `Caddyfile` | the app and HTTPS |
| `deploy/aws_setup.sh`, `upload_data.sh`, `server_setup.sh` | once, in the order below |

## Once

1. `AWS_PROFILE=telfy deploy/aws_setup.sh <instance id>` on the laptop. It prints the address and the image repository.
2. `AWS_PROFILE=telfy deploy/upload_data.sh` on the laptop.
3. The app's secret, typed by its owner, never in a file of this repository. Two values, `ANTHROPIC_API_KEY` and `AIDJ_PASSWORD`,
   in AWS Secrets Manager as `AIDJ/app` (us-east-1, "Other type of secret").
4. `gh secret set ANTHROPIC_API_KEY` for the AI tests in GitHub. A key of its own with a small spend limit is best.
5. Start the server, and on it:
   `git clone https://github.com/AnasYasin/AI-DJ.git /srv/aidj/repo` and `deploy/server_setup.sh <image repository> <address>`.
   Without a domain the address is `<ip with dashes>.sslip.io`, which gets a real certificate too.
6. `gh variable set DEPLOY -b on`, then `gh workflow run CI --ref main` for the first deployment. From then on every merge deploys.

The voice lines (`djdata voice`, `docs/DATA_PIPELINE.md`) are data and are made in the data pipeline. After they are on S3, run
`deploy/server_setup.sh` again, it fetches what is new.

## By hand

- Back to an older version: on the server `sudo NOW=1 deploy/update.sh <commit>`. The last 10 images are kept.
- A new password or key: change the secret, then the same command with the running commit (`cat /srv/aidj/good`).
- A shell on the server without SSH: `aws ssm start-session --target <instance id>`.
- A release: `gh release create v1.0.0 --generate-notes` on the commit that runs.
