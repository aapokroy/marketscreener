"""Current write schema. The original Alembic revision keeps its immutable metadata."""

from sqlalchemy import Column, MetaData, String

from stack import schema_v1 as initial

metadata = MetaData()
bars = initial.bars.to_metadata(metadata)
decisions = initial.decisions.to_metadata(metadata)
deliveries = initial.deliveries.to_metadata(metadata)
dirty = initial.dirty.to_metadata(metadata)
labels = initial.labels.to_metadata(metadata)
labels.append_column(Column('actual_decision', String(8)))
models = initial.models.to_metadata(metadata)
observations = initial.observations.to_metadata(metadata)
predictions = initial.predictions.to_metadata(metadata)
replay = initial.replay.to_metadata(metadata)
reviews = initial.reviews.to_metadata(metadata)
revisions = initial.revisions.to_metadata(metadata)
snapshots = initial.snapshots.to_metadata(metadata)
