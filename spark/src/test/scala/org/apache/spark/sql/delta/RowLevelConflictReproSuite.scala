/*
 * Copyright (2021) The Delta Lake Project Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.spark.sql.delta

import org.apache.spark.sql.delta.DeltaOperations.Truncate
import org.apache.spark.sql.delta.actions.{AddFile, Metadata, RemoveFile}
import org.apache.spark.sql.delta.test.DeltaSQLCommandTest
import io.delta.exceptions.{ConcurrentAppendException, ConcurrentDeleteReadException}

import org.apache.spark.SparkException
import org.apache.spark.sql.QueryTest
import org.apache.spark.sql.catalyst.TableIdentifier
import org.apache.spark.sql.test.SharedSparkSession

/**
 * Reproduces the "false conflict" problem described in the row-level-concurrency explainer:
 * OSS Delta's [[ConflictChecker]] only compares file paths (and, for partitioned tables,
 * partition values) between the current transaction and concurrently-committed transactions.
 * It never inspects *which rows* were actually touched -- not even when Deletion Vectors are
 * enabled and both transactions' row sets are provably disjoint.
 *
 * This suite pins down that behavior with concrete regression tests so that a future row-level
 * conflict-detection change has something concrete to flip from "conflicts" to "does not
 * conflict".
 */
class RowLevelConflictReproSuite
    extends QueryTest
    with SharedSparkSession
    with DeltaSQLCommandTest
    with ConflictResolutionTestUtils {

  private val testTableName = "row_level_conflict_repro_table"

  private def deltaLog: DeltaLog = DeltaLog.forTable(spark, TableIdentifier(testTableName))

  /** An unpartitioned, single-file, DV-enabled table so both UPDATEs necessarily hit one file. */
  private def createUnpartitionedSingleFileDvTable(): Unit = {
    sql(s"DROP TABLE IF EXISTS $testTableName")
    sql(
      s"""CREATE TABLE $testTableName ($ID_COLUMN bigint)
         |USING delta
         |TBLPROPERTIES (
         |  '${DeltaConfigs.ENABLE_DELETION_VECTORS_CREATION.key}' = 'true'
         |)""".stripMargin)
    // numPartitions = 1 => a single physical data file, so ids 10 and 90 below are
    // guaranteed to live in the same AddFile despite never overlapping.
    spark.range(start = 0, end = 100, step = 1, numPartitions = 1)
      .withColumnRenamed("id", ID_COLUMN)
      .write.format("delta").mode("append").saveAsTable(testTableName)
  }

  // End-to-end, SQL-level reproduction: this is what an application actually observes.
  test("two concurrent UPDATEs on disjoint ids in the same file hit a false conflict") {
    withTable(testTableName) {
      createUnpartitionedSingleFileDvTable()
      val ctx = new TestContext(deltaLog)

      // txnA reads the snapshot and stages a DV-based UPDATE for id=10, then pauses right before
      // commit (i.e. analysis + read + prepare have already happened, so its read set is fixed).
      val txnA = Update(rows = Seq(10L), setValue = -1L)
      txnA.start(ctx)

      // txnB updates a completely disjoint id (90) and commits to completion first. Because the
      // table has a single physical file, txnB's DV-based UPDATE removes and re-adds that same
      // file (RemoveFile + AddFile with a new deletion vector) even though id 90 never overlaps
      // with id 10.
      val txnB = Update(rows = Seq(90L), setValue = -2L)
      txnB.execute(ctx)
      assert(txnB.deletionVectorsEnabled(deltaLog), "test assumes a DV-based UPDATE")

      // txnA now tries to commit. Naively one might expect a ConcurrentDeleteReadException here
      // (the file txnA read was removed by a concurrent commit), but
      // checkForAddedFilesThatShouldHaveBeenReadByCurrentTxn runs *first* in
      // ConflictChecker.checkConflicts, and its candidate-file lookup
      // (getFirstFileMatchingPartitionPredicates) treats *any* newly-added file as a conflict
      // once the table is unpartitioned (or the read touched the whole table) -- it never looks
      // at row identity or column stats. So txnB's replacement AddFile trips that check first,
      // and we get ConcurrentAppendException instead. This is, if anything, stronger evidence of
      // the table-level (not just file-level) granularity gap on unpartitioned/clustered tables.
      val e = intercept[SparkException] {
        txnA.commit(ctx)
      }
      assert(e.getCause.isInstanceOf[ConcurrentAppendException],
        s"expected the commit to fail with ConcurrentAppendException, got: ${e.getCause}")
    }
  }

  // White-box isolation of the *other* conflict check named in the original bug report
  // (checkForDeletedFilesAgainstCurrentTxnReadFiles). Reaching it end-to-end via SQL requires
  // suppressing checkForAddedFilesThatShouldHaveBeenReadByCurrentTxn, which -- per the test
  // above -- fires on essentially any concurrent AddFile on an unpartitioned table. The only way
  // to isolate the delete-read check is a concurrent commit that removes a file without adding a
  // replacement, so this test drives the transactions directly with raw actions instead of SQL.
  test("isolated: concurrent removal of a read file (no replacement) yields " +
      "ConcurrentDeleteReadException") {
    withTempDir { dir =>
      val log = DeltaLog.forTable(spark, dir.getCanonicalPath)
      log.startTransaction().commit(
        Seq(Metadata(), AddFile(path = "a", partitionValues = Map.empty, size = 1,
          modificationTime = 1, dataChange = true)),
        DeltaOperations.ManualUpdate)

      // Stand-in for an UPDATE touching id=10: it reads the table's only file, which also
      // happens to hold id=90.
      val txnA = log.startTransaction()
      txnA.filterFiles()

      // Stand-in for a concurrent write scoped to the disjoint id=90 that removes the file
      // outright without adding a replacement (e.g. because every row it held was deleted).
      log.startTransaction().commit(Seq(RemoveFile("a", Some(2L))), Truncate())

      // txnA's own read is now stale -- the file it based its decision on is gone -- even
      // though the concurrent write never touched id=10.
      val e = intercept[ConcurrentDeleteReadException] {
        txnA.commit(Seq(), Truncate())
      }
      assert(e.getMessage.contains("a"))
    }
  }
}
