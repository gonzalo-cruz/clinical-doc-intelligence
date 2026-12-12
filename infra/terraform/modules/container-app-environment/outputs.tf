output "id" {
  description = "Resource ID of the Container Apps managed environment."
  value       = azurerm_container_app_environment.this.id
}

output "default_domain" {
  description = "Default domain assigned to the environment."
  value       = azurerm_container_app_environment.this.default_domain
}

output "log_analytics_workspace_id" {
  description = "Workspace ID, or null when Log Analytics is disabled."
  value       = one(azurerm_log_analytics_workspace.this[*].id)
}

output "log_analytics_workspace_name" {
  description = "Workspace name, or null when Log Analytics is disabled."
  value       = one(azurerm_log_analytics_workspace.this[*].name)
}
