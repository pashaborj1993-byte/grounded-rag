# On-call Runbook

This runbook covers on-call duty for the Platform and Tracking engineering teams.

## Rotation

On-call shifts last one week, from Monday 10:00 to the following Monday 10:00 (CET). Each
shift has a primary and a secondary engineer. Engineers join the rotation after their
first 90 days.

On-call engineers receive a flat compensation of 350 EUR per week of primary duty and
150 EUR per week of secondary duty. Time spent handling incidents outside working hours
can also be taken as time off in lieu, hour for hour.

## Severity levels

| Severity | Definition | Acknowledge within |
|----------|------------|--------------------|
| SEV1 | Tracking or routing is down for all customers, or data loss | 5 minutes |
| SEV2 | Major feature degraded for many customers | 15 minutes |
| SEV3 | Minor degradation, workaround available | 4 working hours |

If the primary does not acknowledge a page within the acknowledgement window, PagerDuty
escalates automatically to the secondary, and then to the engineering manager on duty.

## SEV1 procedure

1. Acknowledge the page and open an incident channel named `#inc-YYYYMMDD-short-name`.
2. Assign an incident commander. By default this is the primary on-call engineer.
3. Post a first status page update within 15 minutes of the incident starting.
4. Update the status page at least every 30 minutes until the incident is resolved.
5. Write a postmortem within five working days. Postmortems are blameless.

## Deployments during incidents

During an active SEV1 or SEV2, all deployments are frozen except the fix for the incident.
The incident commander must approve any deployment.

## Database access

Production database access is read-only by default. Write access requires a break-glass
request in the access portal, is granted for at most 2 hours, and is logged and reviewed
by the security team.
