"""G4 seam. Fixture dispositions are not a conscience or real authority."""
from .contracts import Unavailable


class FixtureAuthority:
    label = 'FICTIONAL FIXTURE ONLY'

    def require(self, capability):
        if capability not in {'local-result', 'explicit-preference'}:
            raise Unavailable('Live authority/adapters, provider and budgets unavailable')
        return self.label
