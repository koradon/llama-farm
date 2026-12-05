Feature: Request errors and autoload servability

  Scenario: A backend request error is returned to the caller without a health penalty
    Given a router node serving model "M" with a healthy (node, model) pair
    When the backend rejects a completion request with HTTP 400
    Then the gateway responds 400 with error code "backend_rejected_request"
    And no failure is recorded for the node or the (node, model) pair
    And the pair stays eligible for the next request

  Scenario: Repeated request errors never open the trial gate
    Given a router node serving model "M"
    When three requests in a row are rejected by the backend with HTTP 400
    Then the (node, model) pair is still healthy
    And no request waits for a cooldown

  Scenario: A server error still counts as a failure
    Given a router node serving model "M"
    When the backend answers three requests with HTTP 500
    Then the (node, model) pair is marked unhealthy

  Scenario: A probe that gets a 4xx counts as a failure
    Given an unhealthy loaded (node, model) pair
    When the gateway probe receives HTTP 400
    Then the failure is recorded and the cooldown restarts

  Scenario: A model without servability evidence is not autoloaded
    Given a router node whose preset lists model "M" with autoload enabled
    And the servability marker for (node, "M") is "absent"
    When a client requests "M"
    Then the gateway does not route the request to that node

  Scenario: A load that exceeds its deadline stops blocking the router
    Given a router node whose model "M" has been loading longer than its deadline
    When a client requests another model "N" on that node
    Then the pair (node, "M") is marked failed with a recorded reason
    And the request for "N" is not held behind "M"
