provider "azurerm" {
  features {}

  # The demo needs exactly these two providers. Declaring them (rather than
  # leaving the v4 default of "legacy") keeps plan-time registration calls
  # small and makes a first apply work on a fresh student subscription. Mocked
  # CI tests never authenticate, so this block does not need cloud access.
  resource_provider_registrations = "none"
  resource_providers_to_register = [
    "Microsoft.App",
    "Microsoft.OperationalInsights",
  ]
}
