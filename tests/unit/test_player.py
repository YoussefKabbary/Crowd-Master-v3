"""The video player: a failure must stop the app, not freeze it."""


class _FailingCapture:
    """A capture whose first read fails, as one did when memory ran out."""

    def get(self, prop):
        return 10

    def set(self, *args):
        pass

    def read(self):
        raise MemoryError("Unable to allocate 2.64 MiB")


def test_a_failed_read_ends_playback_and_keeps_the_error(cm):
    player = cm.VideoPlayerThread(_FailingCapture(), 25.0, cm.Config())
    player.start()
    player.join(timeout=5)
    assert not player.is_alive()
    assert player.ended.is_set()          # the main loop stops on this
    assert isinstance(player.failed, MemoryError)
