"""Curated illustrative scenarios for the architecture decision-support prototype.

The online-booking profiles share the same functional requirements while their
non-functional requirements become progressively stricter. This makes them useful
for an initial sensitivity-to-requirements experiment. All numeric targets are
illustrative and should be reviewed before being used in formal research.
"""

BOOKING_FUNCTIONAL_REQUIREMENTS = [
    "Users can create an account and sign in.",
    "Users can view available appointment slots.",
    "Users can book and cancel an appointment.",
    "The system must prevent two users from booking the same slot.",
]

EXAMPLES = {
    "booking_basic": {
        "id": "booking_basic_v1",
        "label": "Online Booking System — Level 1: Basic",
        "family": "online_booking",
        "complexity_level": "Level 1 — Basic",
        "system_name": "Online Booking System",
        "description": (
            "A small appointment-booking application for one clinic. "
            "A simple deployment is acceptable; the main priorities are correct "
            "booking behavior and ease of maintenance."
        ),
        "functional_requirements": BOOKING_FUNCTIONAL_REQUIREMENTS.copy(),
        "non_functional_requirements": [
            "Support approximately 100 concurrent users under normal load.",
            "Appointment search should respond within 2 seconds under the stated load.",
            "The system should be straightforward for a small team to maintain.",
        ],
        "research_focus": (
            "Baseline profile. Establish what architecture the model recommends "
            "when load and availability constraints are modest."
        ),
        "experiment_note": (
            "Use as the baseline for comparison with booking Levels 2 and 3. "
            "Keep the functional requirements unchanged across all three levels."
        ),
    },
    "booking_growth": {
        "id": "booking_growth_v1",
        "label": "Online Booking System — Level 2: Growth",
        "family": "online_booking",
        "complexity_level": "Level 2 — Growth",
        "system_name": "Online Booking System",
        "description": (
            "The same appointment-booking application, now expected to handle "
            "higher traffic and provide a defined availability target. Functional "
            "behavior remains the same as the basic profile."
        ),
        "functional_requirements": BOOKING_FUNCTIONAL_REQUIREMENTS.copy(),
        "non_functional_requirements": [
            "Support up to 1,000 concurrent users under the target workload.",
            "The 95th-percentile appointment-search response time should be below 500 ms under the target workload.",
            "Monthly service availability should target 99.5%.",
            "The application tier should support horizontal scaling without changing user-facing behavior.",
            "The system should remain straightforward to monitor and maintain.",
        ],
        "research_focus": (
            "Sensitivity to stronger scalability, performance, and availability "
            "requirements while functional requirements stay fixed."
        ),
        "experiment_note": (
            "Compare with Level 1 and record whether the proposed components, "
            "deployment, data management, and trade-off explanations change."
        ),
    },
    "booking_resilient": {
        "id": "booking_resilient_v1",
        "label": "Online Booking System — Level 3: High load & resilience",
        "family": "online_booking",
        "complexity_level": "Level 3 — High load & resilience",
        "system_name": "Online Booking System",
        "description": (
            "The same appointment-booking application must support a much larger "
            "workload and recover from failures while preserving confirmed bookings. "
            "Functional behavior remains the same as the basic profile."
        ),
        "functional_requirements": BOOKING_FUNCTIONAL_REQUIREMENTS.copy(),
        "non_functional_requirements": [
            "Support up to 10,000 concurrent users under the target workload.",
            "The 95th-percentile appointment-search response time should be below 300 ms under the target workload.",
            "Monthly service availability should target 99.95%.",
            "Concurrent booking requests must not result in the same appointment slot being confirmed for multiple users.",
            "A single application-instance failure should not cause confirmed bookings to be lost.",
            "After a major service failure, the recovery time objective is 15 minutes and the recovery point objective is 1 minute.",
        ],
        "research_focus": (
            "Sensitivity to stronger scalability, consistency, and resilience "
            "constraints, including whether the model explains the trade-offs."
        ),
        "experiment_note": (
            "Compare with Levels 1 and 2. These profiles change several NFRs at once, "
            "so they are useful for a complexity progression but do not isolate the "
            "effect of any single requirement. Use one-variable variants for a stricter experiment."
        ),
    },
    "ecommerce": {
        "id": "ecommerce_v1",
        "label": "E-commerce Platform — Standard",
        "family": "ecommerce",
        "complexity_level": "Standard",
        "system_name": "E-commerce Platform",
        "description": (
            "An online store where customers can browse products, place orders, "
            "and track deliveries. The system integrates with an external payment provider."
        ),
        "functional_requirements": [
            "Customers can browse and search the product catalogue.",
            "Customers can add products to a shopping cart.",
            "Customers can place orders and view order status.",
            "The system integrates with an external payment provider.",
            "Customers can track delivery status.",
        ],
        "non_functional_requirements": [
            "Support up to 10,000 concurrent users during a peak sale under the target workload.",
            "The 95th-percentile product-search response time should be below 300 ms under the target workload.",
            "An order must be durably recorded before the system confirms that it was accepted.",
            "Payment retries must not accidentally charge a customer more than once for the same order.",
            "The system should allow the product catalogue and order-processing workload to scale independently if needed.",
        ],
        "research_focus": (
            "A separate domain scenario involving transactions, external integrations, "
            "and potentially independent scaling needs."
        ),
        "experiment_note": (
            "Use as a cross-domain case after the booking-system experiment works. "
            "Do not compare its raw score directly with booking profiles without considering domain differences."
        ),
    },
    "notifications": {
        "id": "notifications_v1",
        "label": "Notification Service — Standard",
        "family": "notification_service",
        "complexity_level": "Standard",
        "system_name": "Notification Service",
        "description": (
            "A service that accepts notification requests and delivers messages "
            "through email or push notifications, including retrying failed deliveries."
        ),
        "functional_requirements": [
            "The service accepts notification requests from other applications.",
            "The service can send email and push notifications.",
            "The service retries deliveries that fail temporarily.",
            "The service records delivery status for each request.",
        ],
        "non_functional_requirements": [
            "Accepted messages must not be silently lost.",
            "The service should handle bursts of up to 5,000 accepted messages per minute.",
            "Delivery workers should be scalable independently of the request API.",
            "Retries should be designed to avoid uncontrolled duplicate notifications.",
        ],
        "research_focus": (
            "A domain scenario emphasizing asynchronous processing, reliability, "
            "message delivery, and scaling worker processes."
        ),
        "experiment_note": (
            "Use as a second domain after the core experiment. Clarify the expected delivery "
            "semantics (for example, at-least-once) before formal scoring."
        ),
    },
}
