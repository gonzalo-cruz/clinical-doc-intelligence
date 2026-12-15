locals {
  # The RG is referenced by name so plan-time checks (the mocked tests in
  # tests/plan.tftest.hcl) need no read access. When create_resource_group is
  # true the module graph still waits for the RG through this reference.
  created_resource_group_name = one(azurerm_resource_group.this[*].name)
  resource_group_name         = coalesce(local.created_resource_group_name, var.resource_group_name)

  # Same runtime contract as infra/azure/containerapp.yaml and the Helm chart:
  # one process, replay mode, the committed bundle seeded into local SQLite.
  environment_variables = {
    CDI_DEMO_MODE       = "replay"
    CDI_DEPLOY_BUNDLE   = "/app/evals/deploy/bundle.json"
    CDI_BUNDLE_ALIAS    = "production"
    CDI_CACHE_DIR       = "/app/evals/deploy/cache/llm"
    MLFLOW_TRACKING_URI = "sqlite:////var/lib/cdi/mlflow/mlflow.db"
    CDI_STATE_DIR       = "/var/lib/cdi/state"
    CDI_REVIEW_DIR      = "/var/lib/cdi/reviews"
    CDI_LOG_JSON        = "1"
  }
}

resource "azurerm_resource_group" "this" {
  count = var.create_resource_group ? 1 : 0

  name     = var.resource_group_name
  location = var.location
  tags     = var.tags
}

module "environment" {
  source = "./modules/container-app-environment"

  name                         = var.environment_name
  resource_group_name          = local.resource_group_name
  location                     = var.location
  enable_log_analytics         = var.enable_log_analytics
  log_analytics_retention_days = var.log_analytics_retention_days
  log_analytics_daily_quota_gb = var.log_analytics_daily_quota_gb
  tags                         = var.tags
}

module "app" {
  source = "./modules/container-app"

  name                         = var.app_name
  resource_group_name          = local.resource_group_name
  container_app_environment_id = module.environment.id
  image                        = var.image
  min_replicas                 = var.min_replicas
  max_replicas                 = var.max_replicas
  environment_variables        = local.environment_variables
  database_url                 = var.database_url
  ghcr_username                = var.ghcr_username
  ghcr_token                   = var.ghcr_token
  tags                         = var.tags
}
