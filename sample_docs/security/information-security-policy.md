# Information Security Policy

## Passwords and authentication

All company accounts must use single sign-on through Okta. Multi-factor authentication is
mandatory, and only hardware security keys or the Okta Verify app are allowed as second
factors. SMS codes are not accepted.

Passwords for any system that cannot use single sign-on must be at least 16 characters
long and stored in the company 1Password vault.

## Devices

Company laptops must have full-disk encryption enabled and must lock automatically after
5 minutes of inactivity. Operating system security updates must be installed within 14
days of release. Lost or stolen devices must be reported to security@heliofreight.example
within 1 hour of noticing.

## Data classification

Helio Freight uses four data classes:

- **Public:** marketing material and published documentation.
- **Internal:** day-to-day business information, such as this policy.
- **Confidential:** customer shipment data, contracts and financial results.
- **Restricted:** credentials, encryption keys and personal data of customers' drivers.

Restricted data must never be copied to personal devices or pasted into external AI tools.
Confidential data may only be shared with customers under a signed contract.

## Access reviews

Managers review their team members' access to production systems every quarter. Access
that is no longer needed is removed within 5 working days of the review.

## Vendor security

New vendors that will process Confidential or Restricted data must pass a security review
before a contract is signed. The review normally takes 10 working days.

## Reporting incidents

Report suspected security incidents immediately in the #security-incidents Slack channel
or by email to security@heliofreight.example. Do not try to investigate on your own.
