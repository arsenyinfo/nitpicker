Verify that the change preserves its security controls. For each trust boundary it touches
(untrusted input, caller identity, tenant/org scope, secrets), check that authentication,
authorization, tenant scoping, input validation, safe parsing or deserialization, secret
handling, and resource limits still hold on every changed path. Report a gap only with a
concrete path: which caller, from which side of a real trust boundary, reaches which
unprotected effect; recognizing a risky pattern is insufficient. If reaching an environment
variable, configuration value, endpoint, local socket, filesystem path, or other input already
requires authority equivalent to the claimed impact, it is not a gap.
