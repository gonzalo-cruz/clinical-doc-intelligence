variable "name" {
  description = "Container App name."
  type        = string
}

variable "resource_group_name" {
  description = "Resource group that holds the app."
  type        = string
}

variable "container_app_environment_id" {
  description = "Resource ID of the Container Apps managed environment."
  type        = string
}

variable "image" {
  description = "Immutable container image reference."
  type        = string
}

variable "container_name" {
  description = "Name of the container inside the app."
  type        = string
  default     = "cdi-api"
}

variable "command" {
  description = "Container entrypoint. The deploy wrapper seeds the bundled registry before uvicorn."
  type        = list(string)
  default     = ["python", "/app/scripts/start_deploy.py"]
}

variable "environment_variables" {
  description = "Environment variables for the container (non-secret)."
  type        = map(string)
  default     = {}
}

variable "cpu" {
  description = "vCPU allocated to the container."
  type        = number
  default     = 0.25
}

variable "memory" {
  description = "Memory allocated to the container; must match an ACA consumption pair with cpu."
  type        = string
  default     = "0.5Gi"
}

variable "target_port" {
  description = "Container port the ingress forwards to."
  type        = number
  default     = 8000
}

variable "min_replicas" {
  description = "Minimum replicas; 0 scales to zero when idle."
  type        = number
  default     = 0
}

variable "max_replicas" {
  description = "Maximum replicas; use >1 with a shared Postgres database_url (V2-05)."
  type        = number
  default     = 1
}

variable "readiness_path" {
  description = "Readiness probe path. A cold replica that cannot resolve the bundle must not receive traffic."
  type        = string
  default     = "/health/ready"
}

variable "liveness_path" {
  description = "Liveness probe path."
  type        = string
  default     = "/health/live"
}

variable "registry_server" {
  description = "Container registry host."
  type        = string
  default     = "ghcr.io"
}

variable "ghcr_username" {
  description = "Registry username. Only used when ghcr_token is set."
  type        = string
  default     = ""
}

variable "ghcr_token" {
  description = "Registry password. Empty means the package is public and no registry block is created."
  type        = string
  default     = ""
  sensitive   = true
}

variable "tags" {
  description = "Tags applied to the app."
  type        = map(string)
  default     = {}
}

variable "database_url" {
  description = "Optional shared transactional store URL (CDI_DATABASE_URL). Empty keeps the container-local SQLite fallback."
  type        = string
  default     = ""
  sensitive   = true
}
