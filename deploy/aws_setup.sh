#!/usr/bin/env bash
# Once, from the laptop. Everything AWS and GitHub need for the deployment:
#   AWS_PROFILE=telfy deploy/aws_setup.sh <instance id>
# Makes: an ECR repository, a role for GitHub (this repository's main branch only), a role for the
# server, and a fixed address. Safe to run again. It makes no key and reads no secret.
set -euo pipefail
server=${1:?the instance id}
export AWS_DEFAULT_REGION=us-east-1
gh_repo=AnasYasin/AI-DJ
account=$(aws sts get-caller-identity --query Account --output text)
arn=arn:aws
echo "account $account, server $server"

# images: the last 10 are kept
aws ecr describe-repositories --repository-names aidj >/dev/null 2>&1 ||
  aws ecr create-repository --repository-name aidj --image-scanning-configuration scanOnPush=true >/dev/null
aws ecr put-lifecycle-policy --repository-name aidj --lifecycle-policy-text '{"rules":[{"rulePriority":1,
  "selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":10},"action":{"type":"expire"}}]}' >/dev/null

# role <name> <who may take it> <what it may do>
role() {
  if aws iam get-role --role-name "$1" >/dev/null 2>&1; then
    aws iam update-assume-role-policy --role-name "$1" --policy-document "$2"
  else
    aws iam create-role --role-name "$1" --assume-role-policy-document "$2" >/dev/null
  fi
  aws iam put-role-policy --role-name "$1" --policy-name aidj --policy-document "$3"
}

# GitHub signs in with a short-lived token. No AWS key is stored there.
oidc=$arn:iam::$account:oidc-provider/token.actions.githubusercontent.com
aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$oidc" >/dev/null 2>&1 ||
  aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com --client-id-list sts.amazonaws.com >/dev/null
role aidj-github '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"sts:AssumeRoleWithWebIdentity",
  "Principal":{"Federated":"'$oidc'"},"Condition":{"StringEquals":{
  "token.actions.githubusercontent.com:aud":"sts.amazonaws.com",
  "token.actions.githubusercontent.com:sub":"repo:'$gh_repo':ref:refs/heads/main"}}}]}' \
  '{"Version":"2012-10-17","Statement":[
  {"Effect":"Allow","Action":"ecr:GetAuthorizationToken","Resource":"*"},
  {"Effect":"Allow","Action":["ecr:BatchCheckLayerAvailability","ecr:InitiateLayerUpload","ecr:UploadLayerPart",
    "ecr:CompleteLayerUpload","ecr:PutImage","ecr:BatchGetImage"],"Resource":"'$arn:ecr:us-east-1:$account':repository/aidj"},
  {"Effect":"Allow","Action":"ssm:SendCommand","Resource":["'$arn:ec2:us-east-1:$account:instance/$server'",
    "'$arn':ssm:us-east-1::document/AWS-RunShellScript"]},
  {"Effect":"Allow","Action":"ssm:GetCommandInvocation","Resource":"*"}]}'

# The server reads its image, its music and its one secret. It can write nothing.
role aidj-live '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"sts:AssumeRole",
  "Principal":{"Service":"ec2.amazonaws.com"}}]}' \
  '{"Version":"2012-10-17","Statement":[
  {"Effect":"Allow","Action":"ecr:GetAuthorizationToken","Resource":"*"},
  {"Effect":"Allow","Action":["ecr:BatchGetImage","ecr:GetDownloadUrlForLayer"],"Resource":"'$arn:ecr:us-east-1:$account':repository/aidj"},
  {"Effect":"Allow","Action":"s3:ListBucket","Resource":"'$arn':s3:::aidj-telfy"},
  {"Effect":"Allow","Action":"s3:GetObject","Resource":"'$arn':s3:::aidj-telfy/*"},
  {"Effect":"Allow","Action":"secretsmanager:GetSecretValue","Resource":"'$arn:secretsmanager:us-east-1:$account':secret:AIDJ/app-*"}]}'
aws iam attach-role-policy --role-name aidj-live --policy-arn $arn:iam::aws:policy/AmazonSSMManagedInstanceCore
if ! aws iam get-instance-profile --instance-profile-name aidj-live >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name aidj-live >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name aidj-live --role-name aidj-live
  sleep 15 # AWS needs a moment before the server can take it
fi
[ "$(aws ec2 describe-iam-instance-profile-associations --filters Name=instance-id,Values="$server" --query 'length(IamInstanceProfileAssociations)')" != 0 ] ||
  aws ec2 associate-iam-instance-profile --instance-id "$server" --iam-instance-profile Name=aidj-live >/dev/null

# a fixed address, about 4 dollars a month
ip=$(aws ec2 describe-addresses --filters Name=tag:Name,Values=aidj-live --query 'Addresses[0].PublicIp' --output text)
if [ "$ip" = None ]; then
  ip=$(aws ec2 allocate-address --tag-specifications 'ResourceType=elastic-ip,Tags=[{Key=Name,Value=aidj-live}]' --query PublicIp --output text)
fi
aws ec2 associate-address --instance-id "$server" --public-ip "$ip" >/dev/null

# the numbers are kept as secrets because the logs of a public repository are public
gh secret set AWS_ACCOUNT_ID -R $gh_repo -b "$account"
gh secret set AWS_INSTANCE_ID -R $gh_repo -b "$server"
echo "address $ip, image repository $account.dkr.ecr.us-east-1.amazonaws.com/aidj"
