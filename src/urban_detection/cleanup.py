"""Remove the billable SageMaker resources this project creates, and nothing else.

The deployment notebook names the model, endpoint configuration and endpoint with the same base name
(`tf2-object-detection-<timestamp>`). This module deletes only resources whose name starts with one of the given
prefixes. It lists first, deletes only when told to, and checks afterwards. The client is passed in, so the tests
run against a fake and nothing here reaches AWS unless a caller hands it a real boto3 client.
"""
from dataclasses import dataclass, field

DEFAULT_PREFIXES = ('tf2-object-detection',)


@dataclass
class Plan:
    endpoints: list = field(default_factory=list)
    endpoint_configs: list = field(default_factory=list)
    models: list = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.endpoints or self.endpoint_configs or self.models)

    def lines(self) -> list[str]:
        return ([f'endpoint        {name}' for name in self.endpoints]
                + [f'endpoint config {name}' for name in self.endpoint_configs]
                + [f'model           {name}' for name in self.models])


def _starts(name: str, prefixes) -> bool:
    return any(name.startswith(prefix) for prefix in prefixes)


def plan(client, prefixes=DEFAULT_PREFIXES) -> Plan:
    """What would be deleted. Read-only."""
    if not prefixes or any(not prefix for prefix in prefixes):
        raise ValueError('Give at least one non-empty name prefix; an empty prefix would match everything.')
    found = Plan()
    for prefix in prefixes:
        found.endpoints += [e['EndpointName'] for e in client.list_endpoints(NameContains=prefix)['Endpoints']
                            if _starts(e['EndpointName'], prefixes)]
        found.endpoint_configs += [c['EndpointConfigName'] for c in client.list_endpoint_configs(NameContains=prefix)['EndpointConfigs']
                                   if _starts(c['EndpointConfigName'], prefixes)]
        found.models += [m['ModelName'] for m in client.list_models(NameContains=prefix)['Models']
                         if _starts(m['ModelName'], prefixes)]
    found.endpoints = sorted(set(found.endpoints))
    found.endpoint_configs = sorted(set(found.endpoint_configs))
    found.models = sorted(set(found.models))
    return found


def delete(client, found: Plan, confirm: bool = False) -> list[str]:
    """Delete what `plan` found. Without confirm=True nothing is deleted and the list of actions is returned."""
    actions = [f'delete {line}' for line in found.lines()]
    if confirm is not True:
        return [f'(dry run) {action}' for action in actions]
    for name in found.endpoints:
        client.delete_endpoint(EndpointName=name)
    for name in found.endpoint_configs:
        client.delete_endpoint_config(EndpointConfigName=name)
    for name in found.models:
        client.delete_model(ModelName=name)
    return actions


def verify(client, prefixes=DEFAULT_PREFIXES) -> Plan:
    """Whatever still exists under the prefixes. An empty plan means the cleanup worked."""
    return plan(client, prefixes)
