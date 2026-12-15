resource "azurerm_container_app" "this" {
  name                         = var.name
  resource_group_name          = var.resource_group_name
  container_app_environment_id = var.container_app_environment_id
  revision_mode                = "Single"
  tags                         = var.tags

  # Public package: no secret and no registry block, so Azure pulls without
  # credentials. Private package: the PAT becomes an app secret, never state-free
  # but never in the repo (see infra/terraform/README.md on remote state).
  dynamic "secret" {
    for_each = var.ghcr_token == "" ? [] : [1]
    content {
      name  = "ghcr-token"
      value = var.ghcr_token
    }
  }

  dynamic "registry" {
    for_each = var.ghcr_token == "" ? [] : [1]
    content {
      server               = var.registry_server
      username             = var.ghcr_username
      password_secret_name = "ghcr-token"
    }
  }

  ingress {
    external_enabled           = true
    target_port                = var.target_port
    transport                  = "auto"
    allow_insecure_connections = false

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas = var.min_replicas
    max_replicas = var.max_replicas
    container {
      name    = var.container_name
      image   = var.image
      cpu     = var.cpu
      memory  = var.memory
      command = var.command

      dynamic "env" {
        for_each = var.environment_variables
        content {
          name  = env.key
          value = env.value
        }
      }

      dynamic "env" {
        for_each = var.database_url == "" ? [] : [var.database_url]
        content {
          name  = "CDI_DATABASE_URL"
          value = env.value
        }
      }

      # Readiness, not liveness, gates traffic: a revision that cannot resolve
      # the bundle or replay cache must stay out of rotation and restart.
      readiness_probe {
        transport               = "HTTP"
        path                    = var.readiness_path
        port                    = var.target_port
        initial_delay           = 5
        interval_seconds        = 10
        timeout                 = 5
        failure_count_threshold = 6
        success_count_threshold = 1
      }

      liveness_probe {
        transport               = "HTTP"
        path                    = var.liveness_path
        port                    = var.target_port
        initial_delay           = 10
        interval_seconds        = 30
        timeout                 = 5
        failure_count_threshold = 3
      }
    }
  }

  lifecycle {
    precondition {
      condition     = var.max_replicas >= var.min_replicas
      error_message = "max_replicas must be greater than or equal to min_replicas."
    }
  }
}
