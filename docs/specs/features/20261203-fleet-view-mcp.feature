Feature: Fleet view API and MCP

  Scenario: Recent chat completions appear in the activity buffer
    Given a registered online host serves model "gemma"
    When a client POSTs /v1/chat/completions with X-Client "llm-ask"
    Then GET /v1/activity lists one entry with client "llm-ask" and status "completed"

  Scenario: Activity buffer is bounded
    Given an activity buffer sized for 3 entries
    When four completions finish
    Then GET /v1/activity returns the three newest entries only

  Scenario: Activity filters by model client and age
    Given mixed activity records exist
    When GET /v1/activity is called with model, client and max_age_s filters
    Then only matching recent entries are returned

  Scenario: MCP capacity tool proxies the gateway
    Given an online host with effective capacity 4 for model "gemma"
    When the MCP capacity tool is called with model "gemma"
    Then it returns total_max_concurrent_requests 4
