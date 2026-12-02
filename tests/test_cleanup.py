import pytest

from urban_detection import cleanup


class FakeSageMaker:
    """Just enough of the boto3 SageMaker client; records every delete call."""

    def __init__(self, endpoints=(), configs=(), models=()):
        self.state = {'e': list(endpoints), 'c': list(configs), 'm': list(models)}
        self.deleted = []

    def _match(self, key, contains):
        return [n for n in self.state[key] if contains in n]

    def list_endpoints(self, NameContains=''):
        return {'Endpoints': [{'EndpointName': n} for n in self._match('e', NameContains)]}

    def list_endpoint_configs(self, NameContains=''):
        return {'EndpointConfigs': [{'EndpointConfigName': n} for n in self._match('c', NameContains)]}

    def list_models(self, NameContains=''):
        return {'Models': [{'ModelName': n} for n in self._match('m', NameContains)]}

    def delete_endpoint(self, EndpointName):
        self.state['e'].remove(EndpointName)
        self.deleted.append(('endpoint', EndpointName))

    def delete_endpoint_config(self, EndpointConfigName):
        self.state['c'].remove(EndpointConfigName)
        self.deleted.append(('config', EndpointConfigName))

    def delete_model(self, ModelName):
        self.state['m'].remove(ModelName)
        self.deleted.append(('model', ModelName))


def make():
    # 'old-tf2-object-detection' contains the prefix but does not start with it; 'other-project' is unrelated.
    names = ['tf2-object-detection-2026', 'other-project', 'old-tf2-object-detection']
    return FakeSageMaker(names, names, names)


def test_plan_matches_only_names_that_start_with_the_prefix():
    found = cleanup.plan(make())
    assert found.endpoints == found.endpoint_configs == found.models == ['tf2-object-detection-2026']


def test_dry_run_deletes_nothing():
    client = make()
    actions = cleanup.delete(client, cleanup.plan(client))
    assert client.deleted == [] and all(a.startswith('(dry run)') for a in actions)


@pytest.mark.parametrize('flag', [1, 'yes', None])
def test_only_literal_true_confirms(flag):
    client = make()
    cleanup.delete(client, cleanup.plan(client), confirm=flag)
    assert client.deleted == []


def test_confirmed_delete_removes_only_project_resources_and_verifies():
    client = make()
    cleanup.delete(client, cleanup.plan(client), confirm=True)
    assert sorted(kind for kind, _ in client.deleted) == ['config', 'endpoint', 'model']
    assert client.state['e'] == ['other-project', 'old-tf2-object-detection']
    assert cleanup.verify(client).empty()


@pytest.mark.parametrize('prefixes', [(), ('',)])
def test_empty_prefix_is_refused(prefixes):
    with pytest.raises(ValueError):
        cleanup.plan(make(), prefixes)
