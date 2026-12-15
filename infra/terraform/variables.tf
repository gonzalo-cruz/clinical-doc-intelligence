variable "location" {
  description = "Azure region for the resource group, environment and app."
  type        = string
  default     = "westeurope"
}

variable "resource_group_name" {
  description = "Resource group that holds the demo. Created when create_resource_group is true."
  type        = string
  default     = "cdi-demo-rg"
}

variable "create_resource_group" {
  description = "Create the resource group instead of reusing an existing one (FO-09's cdi-demo-rg by default)."
  type        = bool
  default     = false
}

variable "environment_name" {
  description = "Container Apps managed environment name."
  type        = string
  default     = "cdi-demo-env"

  validation {
    condition     = can(regex("^[a-z0-9]([a-z0-9-]{0,56}[a-z0-9])?$", var.environment_name))
    error_message = "Use 2-58 lowercase alphanumeric characters or hyphens; the Log Analytics name appends -logs."
  }
}

variable "app_name" {
  description = "Container App name; it becomes the first label of the public FQDN."
  type        = string
  default     = "cdi-demo"

  validation {
    condition     = can(regex("^[a-z0-9]([a-z0-9-]{0,30}[a-z0-9])?$", var.app_name))
    error_message = "Use 2-32 lowercase alphanumeric characters or hyphens."
  }
}

variable "image" {
  description = "Immutable GHCR image reference, e.g. ghcr.io/owner/repo:<commit-sha> or @sha256:<digest>."
  type        = string

  validation {
    condition     = length(trimspace(var.image)) > 0 && !endswith(var.image, ":latest")
    error_message = "Set image to the commit-SHA tag CI published (or a digest); :latest is not reproducible."
  }
}

variable "ghcr_username" {
  description = "GitHub user that owns the GHCR package. Required when ghcr_token is set."
  type        = string
  default     = ""
}

variable "ghcr_token" {
  description = "Fine-grained PAT with read:packages. Empty means the GHCR package is public and Azure pulls anonymously."
  type        = string
  default     = ""
  sensitive   = true

  validation {
    condition     = var.ghcr_token == "" || var.ghcr_username != ""
    error_message = "ghcr_username is required when ghcr_token is set."
  }
}

variable "enable_log_analytics" {
  description = "Attach a Log Analytics workspace to the Container Apps environment. The workspace has no fixed fee; a daily cap bounds ingestion."
  type        = bool
  default     = true
}

variable "log_analytics_retention_days" {
  description = "Log Analytics retention in days. 30 is the free-to-query minimum."
  type        = number
  default     = 30

  validation {
    condition     = var.log_analytics_retention_days >= 30 && var.log_analytics_retention_days <= 730
    error_message = "Azure accepts retention between 30 and 730 days."
  }
}

variable "log_analytics_daily_quota_gb" {
  description = "Daily ingestion cap in GB. The 0.1 GB default is ~3 GB/month, inside the Azure Monitor free grant."
  type        = number
  default     = 0.1

  validation {
    condition     = var.log_analytics_daily_quota_gb >= 0.1
    error_message = "Use at least 0.1 GB so the workspace stays inside the free grant; -1 would remove the cap."
  }
}

variable "min_replicas" {
  description = "Minimum replicas. 0 keeps an idle demo at EUR 0/month."
  type        = number
  default     = 0

  validation {
    condition     = var.min_replicas >= 0
    error_message = "min_replicas cannot be negative."
  }
}

variable "max_replicas" {
  description = "Maximum replicas. Raise above 1 only when database_url points at shared Postgres (V2-05)."
  type        = number
  default     = 1

  validation {
    condition     = var.max_replicas >= 1
    error_message = "max_replicas must be at least 1."
  }
}

variable "database_url" {
  description = "Shared transactional store URL (SQLite/Postgres). Empty keeps the container-local SQLite fallback (ephemeral across scale-to-zero)."
  type        = string
  default     = ""
  sensitive   = true
}

variable "tags" {
  description = "Tags applied to every resource that supports them."
  type        = map(string)
  default = {
    project    = "clinical-doc-intelligence"
    managed_by = "terraform"
  }
}
