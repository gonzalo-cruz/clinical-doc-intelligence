output "app_url" {
  description = "Public HTTPS origin of the Container App (managed certificate)."
  value       = "https://${module.app.fqdn}"
}

output "app_fqdn" {
  description = "Managed FQDN of the Container App, without the scheme."
  value       = module.app.fqdn
}

output "container_app_id" {
  description = "Resource ID of the Container App."
  value       = module.app.id
}

output "container_app_environment_id" {
  description = "Resource ID of the Container Apps managed environment."
  value       = module.environment.id
}

output "resource_group_name" {
  description = "Resource group holding the deployed resources."
  value       = local.resource_group_name
}

output "log_analytics_workspace_id" {
  description = "Log Analytics workspace attached to the environment, or null when disabled."
  value       = module.environment.log_analytics_workspace_id
}
