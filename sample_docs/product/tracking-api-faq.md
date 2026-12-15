# Tracking API FAQ

Answers to common questions from customers integrating with the Helio Freight Tracking API.

## Authentication

### How do customers authenticate?
Every request needs an API key in the `X-Helio-Key` header. Keys are created in the
customer dashboard under Settings > API keys. Each customer can have up to 10 active keys.

### Do API keys expire?
Keys do not expire automatically, but they can be rotated at any time. Keys that have not
been used for 180 days are disabled and the account owner is notified by email.

## Rate limits

The Standard plan allows 100 requests per second per customer. The Enterprise plan allows
1,000 requests per second. Requests over the limit receive HTTP 429 with a `Retry-After`
header.

## Webhooks

### Which events are available?
Webhooks are sent for `shipment.created`, `shipment.picked_up`, `shipment.delayed`,
`shipment.delivered` and `shipment.exception`.

### What happens if a webhook delivery fails?
Failed deliveries are retried with exponential backoff for up to 24 hours: after 1 minute,
5 minutes, 30 minutes, 2 hours, and then every 6 hours. After 24 hours the event is
dropped and appears in the dashboard's failed deliveries list for 7 days.

### How are webhooks signed?
Each webhook includes an `X-Helio-Signature` header containing an HMAC-SHA256 signature of
the request body, made with the webhook's signing secret.

## Data retention

Shipment tracking events are kept for 13 months. After that, events are aggregated and
the raw events are deleted. Enterprise customers can extend retention to 7 years.

## Uptime

The Tracking API has a 99.95% monthly uptime commitment for Enterprise customers and
99.9% for Standard customers. Service credits are described in the customer agreement.
