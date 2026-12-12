output "id" {
  description = "Resource ID of the Container App."
  value       = azurerm_container_app.this.id
}

output "fqdn" {
  description = "Managed FQDN of the latest revision's ingress."
  value       = azurerm_container_app.this.ingress[0].fqdn
}

output "latest_revision_name" {
  description = "Name of the active revision."
  value       = azurerm_container_app.this.latest_revision_name
}
