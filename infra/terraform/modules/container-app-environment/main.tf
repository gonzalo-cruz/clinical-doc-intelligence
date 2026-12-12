resource "azurerm_log_analytics_workspace" "this" {
  count = var.enable_log_analytics ? 1 : 0

  name                = "${var.name}-logs"
  resource_group_name = var.resource_group_name
  location            = var.location
  sku                 = "PerGB2018"
  retention_in_days   = var.log_analytics_retention_days

  # The workspace itself has no monthly fee; this cap keeps ingestion inside
  # the Azure Monitor free grant and protects the student credit.
  daily_quota_gb = var.log_analytics_daily_quota_gb

  tags = var.tags
}

resource "azurerm_container_app_environment" "this" {
  name                = var.name
  resource_group_name = var.resource_group_name
  location            = var.location

  # Omitting logs_destination streams logs only (the FO-09 posture). With the
  # workspace enabled, Container Apps console logs go to Log Analytics.
  logs_destination           = var.enable_log_analytics ? "log-analytics" : null
  log_analytics_workspace_id = one(azurerm_log_analytics_workspace.this[*].id)

  tags = var.tags
}
