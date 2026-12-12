# Plan-only tests with a mocked AzureRM provider. They run in CI without an
# Azure subscription: the provider never authenticates, so the assertions see
# the configuration Terraform would send to ARM (scale-to-zero, probes, image,
# registry secret wiring, Log Analytics cap).

mock_provider "azurerm" {}

# Ambient TF_VAR_* variables from the caller's shell (an --apply run exports
# TF_VAR_ghcr_* for a private package) leak into runs that do not set them, so
# pin the ones that change the plan. The assertions must describe the config,
# not the shell.
variables {
  ghcr_username = ""
  ghcr_token    = ""
}

run "root_plan_uses_the_demo_contract" {
  command = plan

  variables {
    image                 = "ghcr.io/example/clinical-doc-intelligence:abc1234"
    resource_group_name   = "cdi-tf-test-rg"
    create_resource_group = true
  }

  assert {
    condition     = output.resource_group_name == "cdi-tf-test-rg"
    error_message = "The plan must target the isolated test resource group."
  }
}

run "root_plan_can_disable_log_analytics" {
  command = plan

  variables {
    image                 = "ghcr.io/example/clinical-doc-intelligence:abc1234"
    resource_group_name   = "cdi-tf-test-rg"
    create_resource_group = true
    enable_log_analytics  = false
  }

  assert {
    condition     = output.log_analytics_workspace_id == null
    error_message = "Disabling Log Analytics must not create a workspace."
  }
}

run "container_app_scales_to_zero" {
  command = plan

  module {
    source = "./modules/container-app"
  }

  variables {
    name                         = "cdi-demo"
    resource_group_name          = "cdi-demo-rg"
    container_app_environment_id = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/cdi-demo-rg/providers/Microsoft.App/managedEnvironments/cdi-demo-env"
    image                        = "ghcr.io/example/clinical-doc-intelligence:abc1234"
  }

  assert {
    condition     = azurerm_container_app.this.template[0].min_replicas == 0
    error_message = "An idle demo must scale to zero (EUR 0/month)."
  }

  assert {
    condition     = azurerm_container_app.this.template[0].max_replicas == 1
    error_message = "One replica protects the in-memory review queue (D67)."
  }

  assert {
    condition     = azurerm_container_app.this.template[0].container[0].readiness_probe[0].path == "/health/ready"
    error_message = "Readiness must gate traffic on /health/ready."
  }

  assert {
    condition     = length(azurerm_container_app.this.registry) == 0
    error_message = "A public GHCR package must not create a registry block."
  }
}

run "private_ghcr_package_wires_the_secret" {
  command = plan

  module {
    source = "./modules/container-app"
  }

  variables {
    name                         = "cdi-demo"
    resource_group_name          = "cdi-demo-rg"
    container_app_environment_id = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/cdi-demo-rg/providers/Microsoft.App/managedEnvironments/cdi-demo-env"
    image                        = "ghcr.io/example/clinical-doc-intelligence:abc1234"
    ghcr_username                = "example"
    ghcr_token                   = "not-a-real-pat"
  }

  assert {
    condition     = length([for s in azurerm_container_app.this.secret : s if s.name == "ghcr-token"]) == 1
    error_message = "The PAT must be stored as the ghcr-token app secret."
  }

  assert {
    condition     = length([for r in azurerm_container_app.this.registry : r if r.password_secret_name == "ghcr-token"]) == 1
    error_message = "The registry block must reference the ghcr-token secret."
  }

  assert {
    condition     = length([for r in azurerm_container_app.this.registry : r if r.username == "example"]) == 1
    error_message = "The registry block must carry the GHCR username."
  }
}

run "log_analytics_workspace_is_capped" {
  command = plan

  module {
    source = "./modules/container-app-environment"
  }

  variables {
    name                = "cdi-demo-env"
    resource_group_name = "cdi-demo-rg"
    location            = "westeurope"
  }

  assert {
    condition     = azurerm_log_analytics_workspace.this[0].daily_quota_gb == 0.1
    error_message = "The default daily cap must stay inside the Azure Monitor free grant."
  }

  assert {
    condition     = azurerm_container_app_environment.this.logs_destination == "log-analytics"
    error_message = "The environment must forward logs to the workspace when enabled."
  }
}
