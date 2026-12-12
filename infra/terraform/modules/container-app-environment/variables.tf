variable "name" {
  description = "Container Apps managed environment name."
  type        = string
}

variable "resource_group_name" {
  description = "Resource group that holds the environment."
  type        = string
}

variable "location" {
  description = "Azure region for the environment and workspace."
  type        = string
}

variable "enable_log_analytics" {
  description = "Create and attach a Log Analytics workspace."
  type        = bool
  default     = true
}

variable "log_analytics_retention_days" {
  description = "Workspace retention in days."
  type        = number
  default     = 30
}

variable "log_analytics_daily_quota_gb" {
  description = "Daily ingestion cap in GB."
  type        = number
  default     = 0.1
}

variable "tags" {
  description = "Tags applied to every resource."
  type        = map(string)
  default     = {}
}
